"""The scorer must be right, or its numbers mean nothing. Test it with hand-made results."""
import pytest

from consultai import agents, evaluation, tools
from consultai.evaluation import run_all, score, strip_notes, summarise
from fakes import FakeLLM

MATCH = {"id": "t", "kind": "match", "expected_any": ["cs-001"], "needs_rates": True}
FOUND = [{"doc_id": "cs-001", "status": "completed", "outcome": "success", "score": 0.7}]


def draft(text, matches=FOUND, status="draft"):
    return {"status": status, "questions": [], "draft": text, "matches": matches, "approved": True}


GOOD = "Like [cs-001]. Rates [rc-2025] with 15% contingency."


def test_perfect_draft_passes_everything():
    checks = score(MATCH, draft(GOOD))
    assert all(checks.values()) and "uses_rate_card_and_contingency" in checks


@pytest.mark.parametrize("text,failing", [
    ("We will do it well.", "cites_a_source"),
    ("Like [cs-002]. [rc-2025] contingency.", "cites_expected_source"),
    ("Like [cs-001] and [cs-999]. [rc-2025] contingency.", "cites_only_real_sources"),
    ("Like [cs-001].", "uses_rate_card_and_contingency"),
])
def test_each_check_catches_its_own_failure(text, failing):
    checks = score(MATCH, draft(text))
    assert checks[failing] is False


def test_no_draft_means_every_check_fails_not_vacuously_passes():
    checks = score(MATCH, {"status": "needs_clarification", "questions": ["?", "?"], "draft": None, "matches": [], "approved": False})
    assert checks and not any(checks.values())


def test_retrieval_miss_is_reported_separately_from_citation():
    checks = score(MATCH, draft(GOOD, matches=[]))
    assert checks["retrieval_found_expected"] is False


def test_failed_project_must_be_a_lesson():
    item = {"id": "t", "kind": "match", "expected_any": ["cs-004"], "lesson_only": ["cs-004"]}
    m = [{"doc_id": "cs-004", "status": "stopped", "outcome": "failed", "score": 0.5}]
    assert score(item, draft("Proof we can deliver [cs-004].", m))["failed_project_used_as_lesson"] is False
    assert score(item, draft("Lesson: scope grew and it was stopped [cs-004].", m))["failed_project_used_as_lesson"] is True


def test_forbidden_source_is_caught():
    item = {**MATCH, "must_not_cite": ["svc-002"], "needs_rates": False}
    assert score(item, draft("Use [cs-001] and the old service [svc-002]."))["avoids_forbidden_sources"] is False


def test_no_match_request_needs_honest_answer():
    item = {"id": "t", "kind": "no_match"}
    ok = draft("No similar past project found. Start with discovery.", matches=[])
    assert all(score(item, ok).values())
    invented = draft("Based on [cs-001] we can do it.", matches=[])
    bad = score(item, invented)
    assert bad["says_no_similar_project"] is False and bad["cites_no_past_project"] is False


def test_vague_request_passes_only_with_questions_and_no_draft():
    item = {"id": "t", "kind": "vague"}
    asked = {"status": "needs_clarification", "questions": ["a?", "b?"], "draft": None, "matches": [], "approved": False}
    assert score(item, asked) == {"asks_questions_instead_of_drafting": True}
    assert score(item, draft("Here is a draft."))["asks_questions_instead_of_drafting"] is False


def test_reviewer_notes_are_not_scored_as_part_of_the_draft():
    text = "Proposal [cs-001].\n\n## Reviewer notes (unresolved)\n- mentions [cs-999] and [svc-002]"
    assert strip_notes(text) == "Proposal [cs-001]."


def test_summary_math():
    rows = [{"passed": 3, "total": 4, "error": None}, {"passed": 2, "total": 2, "error": "boom"}]
    s = summarise(rows)
    assert (s["checks_passed"], s["checks_total"], s["percent"], s["requests_fully_passing"], s["errors"]) == (5, 6, 83.3, 1, 1)


ANALYST = {"vague": False, "questions": [], "requirements": ["x"], "industry": "banking"}
REQ = [{"id": "r1", "kind": "match", "expected_any": ["cs-001"], "request": "Move our bank's regulatory reports to the cloud."}]


async def test_loop_off_keeps_first_draft_and_loop_on_rewrites(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    bad, good = "We will do it.", "Like [cs-001]. Risk: delays [cs-001]."
    off = await run_all(lambda i: FakeLLM(ANALYST, [bad], [[]]), REQ, max_revisions=0)
    on = await run_all(lambda i: FakeLLM(ANALYST, [bad, good], [["no sources"], []]), REQ, max_revisions=1)
    assert off[0]["passed"] < off[0]["total"] and on[0]["passed"] == on[0]["total"]


async def test_a_crash_counts_as_failure_and_does_not_stop_the_run(tmp_path, monkeypatch):
    class Boom:
        async def complete(self, system, user):
            raise ConnectionError("model is down")

    real_dir, real_rev = tools.DRAFTS_DIR, agents.MAX_REVISIONS
    rows = await run_all(lambda i: Boom(), REQ * 2, max_revisions=0)
    assert len(rows) == 2 and all(r["passed"] == 0 and "model is down" in r["error"] for r in rows)
    assert tools.DRAFTS_DIR == real_dir and agents.MAX_REVISIONS == real_rev   # settings restored


async def test_eval_never_writes_into_the_real_drafts_folder(tmp_path):
    before = set(tools.DRAFTS_DIR.glob("*")) if tools.DRAFTS_DIR.exists() else set()
    await run_all(lambda i: FakeLLM(ANALYST, ["Like [cs-001]."], [[]]), REQ, max_revisions=0)
    after = set(tools.DRAFTS_DIR.glob("*")) if tools.DRAFTS_DIR.exists() else set()
    assert before == after


def test_request_file_is_valid():
    items = evaluation.load_requests()
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)) >= 10
    assert {i["kind"] for i in items} == {"match", "no_match", "vague"}
    assert all(i["request"].strip() for i in items)


@pytest.mark.parametrize("flag,provider,expected", [
    (True, None, True), (False, "demo", True), (True, "anthropic", True),
    (False, None, False), (False, "openai_compat", False), (False, "anthropic", False),
])
def test_demo_scores_are_never_reported_as_quality_scores(flag, provider, expected):
    from consultai.evaluation import use_demo
    assert use_demo(flag, provider) is expected
