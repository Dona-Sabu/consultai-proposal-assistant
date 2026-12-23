"""Regression tests for bugs A-F found in the code review.

Each bug has tests that FAIL on the buggy code and pass once it is fixed.
Tests marked "guard" pass before and after: they stop a fix from over-correcting.
"""
import anthropic
import httpx
import pytest

from consultai import tools
from consultai.agents import check_draft, run
from consultai.api import app, model
from consultai.evaluation import score
from fakes import FakeLLM

REQ = "We want to move our bank's monthly regulatory reports to the cloud."
ANALYST = {"vague": False, "questions": [], "requirements": ["Move 40 reports"], "industry": "banking"}
GOOD_DRAFT = "## Understanding\nLike [cs-001]. Risk: approvals delayed the plan [cs-001].\n[rc-2026] with contingency."


@pytest.fixture(autouse=True)
def drafts_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)


class Recorder:
    """Fake model that remembers every prompt it was given, per role."""

    def __init__(self, writer_text=GOOD_DRAFT, reviewer_reply='{"issues": []}'):
        self.writer_text, self.reviewer_reply = writer_text, reviewer_reply
        self.prompts: dict[str, list[str]] = {}

    async def complete(self, system, user):
        role = system.split()[0].split(":")[1].strip(".")
        self.prompts.setdefault(role, []).append(user)
        if role == "ANALYST":
            import json
            return json.dumps(ANALYST)
        return self.writer_text if role == "WRITER" else self.reviewer_reply


# ---------------------------------------------------------------- Bug A
@pytest.mark.parametrize("flag", ["false", "False", "no"])
async def test_a_string_false_from_the_model_is_not_treated_as_vague(flag):
    llm = FakeLLM({**ANALYST, "vague": flag}, [GOOD_DRAFT], [[]])
    out = await run(REQ, llm)
    assert out["vague"] is False
    assert "WRITER" in llm.calls, "a clear request must reach the Writer"


@pytest.mark.parametrize("flag", ["true", "True", "yes"])
async def test_a_guard_string_true_is_still_vague(flag):
    vague = {"vague": flag, "questions": ["Which systems?", "Deadline?"], "requirements": [], "industry": None}
    llm = FakeLLM(vague, [], [])
    out = await run("make us digital", llm)
    assert out["vague"] is True and llm.calls == ["ANALYST"]


# ---------------------------------------------------------------- Bug B
async def test_b_writer_gets_the_full_project_text_not_a_300_character_cut():
    rec = Recorder()
    await run(REQ, rec)
    prompt = rec.prompts["WRITER"][0]
    # three facts from three different parts of cs-001: effort, team, and the end of the file
    assert "16 weeks" in prompt, "effort line was cut off"
    assert "team of 7" in prompt, "team size was cut off"
    assert "Data-residency approval took 5 weeks longer" in prompt, "risks section was cut off"


# ---------------------------------------------------------------- Bug C
LESSON_WITH_SOURCES = ("## Risks\nLesson: scope grew and the project was stopped [cs-004].\n\n"
                       "## Sources\n[cs-004] [rc-2026]")
MATCHES_FAILED = [{"doc_id": "cs-004", "status": "stopped", "outcome": "failed"}]


def test_c_reviewer_accepts_a_lesson_that_is_also_listed_under_sources():
    assert check_draft(LESSON_WITH_SOURCES, MATCHES_FAILED) == []


def test_c_eval_scorer_accepts_a_lesson_that_is_also_listed_under_sources():
    item = {"id": "t", "kind": "match", "expected_any": ["cs-004"], "lesson_only": ["cs-004"]}
    result = {"status": "draft", "questions": [], "draft": LESSON_WITH_SOURCES, "matches": MATCHES_FAILED, "approved": True}
    assert score(item, result)["failed_project_used_as_lesson"] is True


def test_c_guard_failed_project_praised_in_the_body_is_still_flagged_even_with_sources():
    praised = "## Proof\nOur great win [cs-004] shows we deliver.\n\n## Sources\n[cs-004]"
    assert any("cs-004" in i for i in check_draft(praised, MATCHES_FAILED))
    item = {"id": "t", "kind": "match", "expected_any": ["cs-004"], "lesson_only": ["cs-004"]}
    result = {"status": "draft", "questions": [], "draft": praised, "matches": MATCHES_FAILED, "approved": True}
    assert score(item, result)["failed_project_used_as_lesson"] is False


# ---------------------------------------------------------------- Bug D
@pytest.mark.parametrize("reply", ["Looks good!", "Looks good to me. No problems found.", ""])
async def test_d_prose_from_the_reviewer_is_not_an_issue(reply):
    rec = Recorder(reviewer_reply=reply)
    out = await run(REQ, rec)
    assert out["issues"] == []
    assert out["approved"] is True
    assert len(rec.prompts["WRITER"]) == 1, "a clean draft must not be rewritten because the reviewer replied in prose"


async def test_d_guard_json_issues_from_the_reviewer_are_still_honoured():
    rec = Recorder(reviewer_reply='{"issues": ["Risks section is missing"]}')
    out = await run(REQ, rec)
    assert "Risks section is missing" in out["draft"]  # kept as unresolved notes after the one rewrite
    assert len(rec.prompts["WRITER"]) == 2 and out["approved"] is False


# ---------------------------------------------------------------- Bug E
REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls, code):
    return cls("provider says no", response=httpx.Response(code, request=REQUEST), body=None)


@pytest.fixture
def reset_overrides():
    yield
    app.dependency_overrides.clear()


@pytest.mark.parametrize("make_error", [
    lambda: anthropic.APIConnectionError(request=REQUEST),
    lambda: _status_error(anthropic.RateLimitError, 429),
    lambda: _status_error(anthropic.InternalServerError, 529),
    lambda: _status_error(anthropic.AuthenticationError, 401),
], ids=["connection", "rate-limit", "overloaded", "bad-key"])
async def test_e_claude_sdk_errors_give_a_clean_502_not_a_crash(make_error, reset_overrides):
    class ClaudeDown:
        async def complete(self, system, user):
            raise make_error()

    app.dependency_overrides[model] = lambda: ClaudeDown()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/draft", json={"request": REQ})
    assert resp.status_code == 502
    assert resp.json()["detail"]


# ---------------------------------------------------------------- Bug F
FOUND = [{"doc_id": i, "status": "completed", "outcome": "success"} for i in ("cs-001", "cs-002", "cs-005")]


@pytest.mark.parametrize("text", [
    "Similar to (cs-001) in scope.",
    "Similar projects [cs-001, cs-005].",
    "Similar projects [cs-001; cs-002] and (see cs-005).",
])
def test_f_grouped_and_parenthetical_citations_count_as_citations(text):
    assert not any("cites no sources" in i for i in check_draft(text, FOUND))


def test_f_an_invented_id_inside_a_group_is_caught():
    issues = check_draft("Similar to [cs-001, cs-999].", FOUND)
    assert any("cs-999" in i for i in issues)


def test_f_a_failed_project_hidden_inside_a_group_is_caught():
    matches = FOUND + [{"doc_id": "cs-004", "status": "stopped", "outcome": "failed"}]
    issues = check_draft("Our proven wins [cs-001, cs-004] show we deliver.", matches)
    assert any("cs-004" in i for i in issues)


def test_f_eval_scorer_understands_grouped_and_parenthetical_citations():
    item = {"id": "t", "kind": "match", "expected_any": ["cs-001"], "needs_rates": True}
    draft = "Like (cs-001). Rates [rc-2026, cs-001] with contingency."
    result = {"status": "draft", "questions": [], "draft": draft,
              "matches": [{"doc_id": "cs-001", "status": "completed", "outcome": "success"}], "approved": True}
    checks = score(item, result)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
