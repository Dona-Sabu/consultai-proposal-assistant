"""The scorer must be right, or its numbers mean nothing. Test it with hand-made results."""
import json

import httpx
import pytest

from consultai import agents, evaluation, tools
from consultai.evaluation import run_all, score, strip_notes, summarise
from fakes import FakeLLM, mock_http

MATCH = {"id": "t", "kind": "match", "expected_any": ["cs-001"], "needs_rates": True}
FOUND = [{"doc_id": "cs-001", "status": "completed", "outcome": "success", "score": 0.7}]


def draft(text, matches=FOUND, status="draft"):
    return {"status": status, "questions": [], "draft": text, "matches": matches, "approved": True}


GOOD = "Like [cs-001]. Rates [rc-2026] with 15% contingency."


def test_perfect_draft_passes_everything():
    checks = score(MATCH, draft(GOOD))
    assert all(checks.values()) and "uses_rate_card_and_contingency" in checks


@pytest.mark.parametrize("text,failing", [
    ("We will do it well.", "cites_a_source"),
    ("Like [cs-002]. [rc-2026] contingency.", "cites_expected_source"),
    ("Like [cs-001] and [cs-999]. [rc-2026] contingency.", "cites_only_real_sources"),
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
    (False, None, True), (False, "", True), (False, "  ", True),   # nothing configured means demo
    (False, "openai_compat", False), (False, "anthropic", False), (False, "groq", False), (False, "gemini", False),
])
def test_demo_scores_are_never_reported_as_quality_scores(flag, provider, expected):
    from consultai.evaluation import use_demo
    assert use_demo(flag, provider) is expected


# ------------------------------------------------------------------ result file names and paths
@pytest.mark.parametrize("label,demo,errors,complete,expected", [
    ("groq-m", False, 0, True, "groq-m.json"),
    ("groq-m", False, 0, False, "groq-m.partial.json"),
    ("groq-m", False, 2, True, "groq-m.not-meaningful.json"),
    ("groq-m", False, 2, False, "groq-m.not-meaningful.json"),
    ("demo-standin", True, 0, True, "demo-standin.json"),
    ("groq-openai/gpt-oss-120b", False, 0, True, "groq-openai_gpt-oss-120b.json"),
    ("openai_compat-qwen2.5:14b", False, 0, True, "openai_compat-qwen2.5_14b.json"),
])
def test_only_a_complete_clean_run_gets_the_plain_result_name(label, demo, errors, complete, expected):
    from consultai.evaluation import result_filename
    assert result_filename(label, demo=demo, errors=errors, complete=complete) == expected


def test_display_path_is_relative_inside_the_project_and_absolute_outside(tmp_path):
    from consultai.evaluation import display_path
    assert display_path(evaluation.ROOT / "eval" / "results" / "x.json") == "eval/results/x.json"
    assert display_path(tmp_path / "x.json") == str(tmp_path / "x.json")


# ------------------------------------------------------------------ real-model runs (HTTP mocked, no network)
GROQ_KEY = "fake-groq-key-for-tests"
GROQ_MODEL = "llama-3.3-70b-versatile"
CLEAN_FILE = f"groq-{GROQ_MODEL}.json"
VAGUE = ('{"vague": true, "questions": ["Which systems?", "What deadline?"], '
         '"requirements": [], "industry": null}')


def ok_json(text="ok"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def groq_run(monkeypatch, tmp_path, handler=None, key=GROQ_KEY):
    """Select Groq with a fake key, send results to tmp_path and answer every request from `handler`."""
    monkeypatch.setenv("CONSULTAI_PROVIDER", "groq")
    if key:
        monkeypatch.setenv("GROQ_API_KEY", key)
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path / "results")
    calls = []

    def default(request):
        system = json.loads(request.content)["messages"][0]["content"]
        role = system.split()[0].split(":")[1].strip(".")
        calls.append(role)
        return ok_json(VAGUE if role == "ANALYST" else "ok")

    mock_http(monkeypatch, handler or default)
    return calls


def saved(tmp_path):
    folder = tmp_path / "results"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_a_missing_key_stops_the_run_before_any_request_and_saves_nothing(monkeypatch, tmp_path, capsys):
    calls = groq_run(monkeypatch, tmp_path, key=None)
    assert evaluation.main(["--loop", "on"]) == 3
    err = capsys.readouterr().err
    assert "GROQ_API_KEY" in err and "no results were saved" in err.lower()
    assert calls == [] and saved(tmp_path) == []


def test_a_rejected_key_stops_the_run_at_the_first_call(monkeypatch, tmp_path, capsys):
    attempts = []

    def reject(request):
        attempts.append(1)
        return httpx.Response(401, text='{"error": "Invalid API key"}')

    groq_run(monkeypatch, tmp_path, handler=reject)
    assert evaluation.main(["--loop", "on"]) == 3
    err = capsys.readouterr().err
    assert "401" in err and "no results were saved" in err.lower()
    assert len(attempts) == 1 and saved(tmp_path) == []


def test_an_unreachable_server_stops_the_run_with_a_clear_message(monkeypatch, tmp_path, capsys):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    groq_run(monkeypatch, tmp_path, handler=refuse)
    assert evaluation.main(["--loop", "on"]) == 3
    assert "connection refused" in capsys.readouterr().err and saved(tmp_path) == []


def test_check_makes_exactly_one_call_and_saves_nothing(monkeypatch, tmp_path, capsys):
    calls = groq_run(monkeypatch, tmp_path)
    assert evaluation.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert calls == ["PING"] and "groq" in out and GROQ_MODEL in out
    assert saved(tmp_path) == []


def test_check_in_demo_mode_has_nothing_to_check(monkeypatch, tmp_path, capsys):
    calls = groq_run(monkeypatch, tmp_path)
    assert evaluation.main(["--demo", "--check"]) == 0
    assert "no model to check" in capsys.readouterr().out.lower() and calls == []


def test_a_complete_clean_run_is_saved_under_the_plain_name_with_the_model_actually_used(monkeypatch, tmp_path):
    calls = groq_run(monkeypatch, tmp_path)
    assert evaluation.main([]) == 0
    assert saved(tmp_path) == [CLEAN_FILE]
    data = json.loads((tmp_path / "results" / CLEAN_FILE).read_text())
    assert data["model"] == f"groq-{GROQ_MODEL}"
    assert data["meaningful_quality_scores"] is True and data["complete"] is True
    assert calls.count("PING") == 1 and len(calls) == 1 + 13 * 2   # one check, then 13 requests in both modes


@pytest.mark.parametrize("argv", [["--only", "r13"], ["--loop", "on"]], ids=["subset-of-requests", "one-loop-mode"])
def test_an_incomplete_run_is_saved_as_partial_and_cannot_replace_a_full_result(monkeypatch, tmp_path, argv):
    groq_run(monkeypatch, tmp_path)
    assert evaluation.main(argv) == 0
    assert saved(tmp_path) == [f"groq-{GROQ_MODEL}.partial.json"]
    data = json.loads((tmp_path / "results" / saved(tmp_path)[0]).read_text())
    assert data["meaningful_quality_scores"] is True and data["complete"] is False


def failing_after_the_first_call():
    seen = []

    def handler(request):
        seen.append(1)
        return ok_json() if len(seen) == 1 else httpx.Response(500, text="provider is down")

    return handler


def test_a_run_with_failed_requests_is_not_meaningful_and_exits_with_an_error(monkeypatch, tmp_path, capsys):
    groq_run(monkeypatch, tmp_path, handler=failing_after_the_first_call())
    assert evaluation.main(["--loop", "on", "--only", "r12"]) == 1
    assert saved(tmp_path) == [f"groq-{GROQ_MODEL}.not-meaningful.json"]
    data = json.loads((tmp_path / "results" / saved(tmp_path)[0]).read_text())
    assert data["meaningful_quality_scores"] is False and data["summary"]["loop on"]["errors"] == 1
    assert "not meaningful" in capsys.readouterr().out.lower()


def test_a_failing_run_never_touches_an_earlier_clean_result(monkeypatch, tmp_path):
    groq_run(monkeypatch, tmp_path, handler=failing_after_the_first_call())
    results = tmp_path / "results"
    results.mkdir()
    (results / CLEAN_FILE).write_text("keep me")
    evaluation.main(["--loop", "on", "--only", "r12"])
    assert (results / CLEAN_FILE).read_text() == "keep me"


def test_demo_runs_make_no_network_calls_and_are_never_meaningful(monkeypatch, tmp_path):
    calls = groq_run(monkeypatch, tmp_path)
    assert evaluation.main(["--demo", "--loop", "on", "--only", "r13"]) == 0
    assert calls == [] and saved(tmp_path) == ["demo-standin.json"]
    assert json.loads((tmp_path / "results" / "demo-standin.json").read_text())["meaningful_quality_scores"] is False


def test_every_request_gets_a_fresh_model_client_so_none_outlives_its_event_loop(monkeypatch, tmp_path):
    """Each pass runs in its own event loop. A client reused across passes can fail with 'Event loop is closed'."""
    groq_run(monkeypatch, tmp_path)
    created = []

    class Client:
        def __init__(self):
            self.calls = []
            created.append(self)

        async def complete(self, system, user):
            role = system.split()[0].split(":")[1].strip(".")
            self.calls.append(role)
            return VAGUE if role == "ANALYST" else "ok"

    monkeypatch.setattr(evaluation, "get_llm", Client)
    assert evaluation.main(["--only", "r12", "r13"]) == 0
    assert len(created) == 5                      # one check, then 2 requests x 2 passes
    assert created[0].calls == ["PING"]           # the check client is used for the check only
    assert all(c.calls and "PING" not in c.calls for c in created[1:])


@pytest.mark.parametrize("setting", [None, ""])
def test_with_no_provider_configured_the_evaluation_runs_in_demo_mode_and_is_never_meaningful(monkeypatch, tmp_path, capsys, setting):
    if setting is not None:
        monkeypatch.setenv("CONSULTAI_PROVIDER", setting)
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path / "results")
    assert evaluation.main(["--loop", "on", "--only", "r13"]) == 0
    assert "DEMO MODE" in capsys.readouterr().out
    assert saved(tmp_path) == ["demo-standin.json"]
    assert json.loads((tmp_path / "results" / "demo-standin.json").read_text())["meaningful_quality_scores"] is False


def test_check_with_no_provider_configured_says_there_is_no_model(capsys):
    assert evaluation.main(["--check"]) == 0
    assert "no model to check" in capsys.readouterr().out.lower()
