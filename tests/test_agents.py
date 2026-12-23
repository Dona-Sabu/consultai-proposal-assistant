"""Test the agent graph with a scripted fake model (no network, no key, no cost)."""
import json

import pytest

from consultai import agents, tools
from consultai.agents import check_draft, run


class FakeLLM:
    """Plays back prepared replies and records what each role was asked."""

    def __init__(self, analyst, writer_drafts, reviewer_issues):
        self.analyst, self.writer_drafts, self.reviewer_issues = analyst, list(writer_drafts), list(reviewer_issues)
        self.calls = []

    async def complete(self, system, user):
        role = system.split()[0].split(":")[1].strip(".")
        self.calls.append(role)
        if role == "ANALYST":
            return json.dumps(self.analyst)
        if role == "WRITER":
            return self.writer_drafts.pop(0)
        return json.dumps({"issues": self.reviewer_issues.pop(0)})


GOOD_ANALYST = {"vague": False, "questions": [], "requirements": ["Move 40 reports", "Keep data in region"], "industry": "banking"}
GOOD_DRAFT = "## Understanding\nSimilar to [cs-001]. Risks: approvals delayed 5 weeks [cs-001].\n## Sources\n[cs-001] [rc-2025]"
BAD_DRAFT = "## Understanding\nWe will move the reports. Trust us."


@pytest.fixture(autouse=True)
def drafts_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    return tmp_path


REQ = "We want to move our bank's monthly regulatory reports to the cloud."


async def test_happy_path_goes_through_all_roles_once(drafts_in_tmp):
    llm = FakeLLM(GOOD_ANALYST, [GOOD_DRAFT], [[]])
    out = await run(REQ, llm)
    assert llm.calls == ["ANALYST", "WRITER", "REVIEWER"]
    assert out["approved"] and out["matches"][0]["doc_id"] == "cs-001"
    assert len(list(drafts_in_tmp.iterdir())) == 1


async def test_vague_request_asks_questions_and_stops(drafts_in_tmp):
    vague = {"vague": True, "questions": ["Which systems?", "What deadline?"], "requirements": [], "industry": None}
    llm = FakeLLM(vague, [], [])
    out = await run("make us digital", llm)
    assert llm.calls == ["ANALYST"]
    assert out["questions"] == ["Which systems?", "What deadline?"] and "draft" not in out
    assert list(drafts_in_tmp.iterdir()) == []


async def test_reviewer_sends_bad_draft_back_once_then_approves():
    llm = FakeLLM(GOOD_ANALYST, [BAD_DRAFT, GOOD_DRAFT], [["Does not cite sources"], []])
    out = await run(REQ, llm)
    assert llm.calls == ["ANALYST", "WRITER", "REVIEWER", "WRITER", "REVIEWER"]
    assert out["approved"] and out["draft"] == GOOD_DRAFT


async def test_gives_up_after_one_rewrite_and_shows_unresolved_notes():
    llm = FakeLLM(GOOD_ANALYST, [BAD_DRAFT, BAD_DRAFT], [["Missing risks"], ["Missing risks"]])
    out = await run(REQ, llm)
    assert llm.calls.count("WRITER") == 2          # never loops forever
    assert not out["approved"]
    assert "Reviewer notes (unresolved)" in out["draft"] and "Missing risks" in out["draft"]


async def test_unrelated_request_says_no_similar_project():
    analyst = {**GOOD_ANALYST, "industry": None, "requirements": ["Design a rocket engine"]}
    llm = FakeLLM(analyst, ["No similar past project found. We would need discovery first."], [[]])
    out = await run("design a rocket engine for a satellite launch", llm)
    assert out["matches"] == [] and out["approved"]


# ---- rule checks that do not depend on the model ----
M = [{"doc_id": "cs-001", "status": "completed", "outcome": "success"},
     {"doc_id": "cs-004", "status": "stopped", "outcome": "failed"},
     {"doc_id": "svc-002", "status": "deprecated", "outcome": ""}]


def test_flags_missing_sources():
    assert any("cites no sources" in i for i in check_draft("We will do it.", M))


def test_flags_invented_source():
    assert any("cs-999" in i for i in check_draft("As in [cs-999] and [cs-001].", M))


def test_flags_failed_project_cited_as_success():
    assert any("cs-004" in i for i in check_draft("Our great win [cs-004] proves we can deliver.", M))


def test_allows_failed_project_used_as_lesson():
    assert not check_draft("Lesson: scope grew and the project was stopped [cs-004]. See [cs-001].", M)


def test_flags_deprecated_service():
    assert any("deprecated" in i for i in check_draft("We offer nightly ETL [svc-002] and [cs-001].", M))


def test_flags_citation_when_nothing_matched():
    assert check_draft("Based on [cs-001] we can do it.", [])
    assert not check_draft("No similar past project found.", [])
