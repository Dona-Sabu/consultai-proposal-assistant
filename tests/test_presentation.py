"""How a finished run is described to a person: verdict, sources, review table and step trace."""
import pytest

from consultai.agents import REVIEW_RULES, RULES
from consultai.presentation import MODEL_REVIEW_LABEL, describe_step, review_rows, sources_rows, trace_rows, verdict

MATCH = {"doc_id": "cs-001", "title": "Monthly reporting moved to the cloud", "type": "case_study",
         "status": "completed", "outcome": "success", "score": 0.71, "text": "long text"}
CLEAN = {key: [] for key, _ in RULES}
RATES = {"id": "rc-2026", "status": "current", "valid_until": "2027-12-31"}


@pytest.mark.parametrize("final,expected", [
    ({"vague": True}, ("Needs clarification", "info")),
    ({"vague": False, "approved": True}, ("Approved", "ok")),
    ({"vague": False, "approved": False}, ("Needs human review", "warn")),
])
def test_verdict(final, expected):
    assert verdict(final) == expected


def test_sources_rows_use_readable_columns_and_hide_the_full_text():
    assert sources_rows([MATCH]) == [{"ID": "cs-001", "Title": "Monthly reporting moved to the cloud", "Type": "case study",
                                      "Status": "completed", "Outcome": "success", "Score": 0.71}]


def test_sources_rows_show_n_a_for_missing_status_or_outcome():
    row = sources_rows([{**MATCH, "status": "", "outcome": ""}])[0]
    assert row["Status"] == "n/a" and row["Outcome"] == "n/a"


def test_sources_rows_for_no_matches_is_an_empty_list():
    assert sources_rows([]) == []


def test_review_table_has_one_row_per_rule_plus_the_model_review():
    rows = review_rows(CLEAN, [])
    assert [r["Check"] for r in rows] == list(REVIEW_RULES) + [MODEL_REVIEW_LABEL]
    assert all(r["Result"] == "Passed" and r["Detail"] == "" for r in rows)


def test_review_table_marks_the_failed_rule_and_shows_its_issue():
    issues = {**CLEAN, "failed_as_lesson": ["[cs-004] is a failed project but is cited without saying so."]}
    rows = {r["Check"]: r for r in review_rows(issues, [])}
    failed = rows[dict(RULES)["failed_as_lesson"]]
    assert failed["Result"] == "Failed" and "cs-004" in failed["Detail"]
    assert sum(r["Result"] == "Failed" for r in rows.values()) == 1


def test_review_table_shows_the_models_issues_on_its_own_row():
    rows = review_rows(CLEAN, ["Risks section is missing", "No timeline"])
    model = rows[-1]
    assert model["Check"] == MODEL_REVIEW_LABEL and model["Result"] == "Failed"
    assert model["Detail"] == "Risks section is missing; No timeline"
    assert all(r["Result"] == "Passed" for r in rows[:-1])


@pytest.mark.parametrize("node,data,expected", [
    ("analyst", {"vague": False, "requirements": ["a", "b", "c"], "industry": "banking", "questions": []},
     "Extracted 3 requirements; industry: banking"),
    ("analyst", {"vague": False, "requirements": ["a"], "industry": None, "questions": []},
     "Extracted 1 requirement; industry not identified"),
    ("analyst", {"vague": True, "requirements": [], "industry": None, "questions": ["q1", "q2"]},
     "Request is too vague: 2 clarifying questions"),
    ("analyst", {"vague": True, "requirements": [], "industry": None, "questions": ["q1"]},
     "Request is too vague: 1 clarifying question"),
    ("research", {"matches": [MATCH, {**MATCH, "doc_id": "cs-002", "score": 0.39}], "rates": RATES},
     "Found 2 matching documents (best: cs-001, score 0.71); rate card rc-2026 is current"),
    ("research", {"matches": [MATCH], "rates": RATES},
     "Found 1 matching document (best: cs-001, score 0.71); rate card rc-2026 is current"),
    ("research", {"matches": [], "rates": RATES}, "No similar past project found; rate card rc-2026 is current"),
    ("research", {"matches": [], "rates": {**RATES, "status": "expired"}},
     "No similar past project found; rate card rc-2026 expired on 2027-12-31"),
    ("research", {"matches": [], "rates": {**RATES, "status": "not_yet_valid", "valid_from": "2026-01-01"}},
     "No similar past project found; rate card rc-2026 is not valid until 2026-01-01"),
    ("writer", {"draft": "one two three four", "drafts": 1}, "Draft 1 written (4 words)"),
    ("writer", {"draft": "one two", "drafts": 2}, "Draft 2 written after review (2 words)"),
    ("reviewer", {"issues": []}, "No issues found"),
    ("reviewer", {"issues": ["a"]}, "1 issue found"),
    ("reviewer", {"issues": ["a", "b"]}, "2 issues found"),
    ("finish", {"approved": True, "saved_file": "x.md"}, "Approved; saved as x.md"),
    ("finish", {"approved": False, "saved_file": "x.md"}, "Needs human review; saved as x.md"),
    ("something_new", {}, "Completed"),
])
def test_describe_step(node, data, expected):
    assert describe_step(node, data) == expected


def test_trace_rows_name_the_steps_and_round_the_times():
    rows = trace_rows([{"node": "analyst", "seconds": 0.00412, "detail": "Extracted 3 requirements; industry: banking"},
                       {"node": "finish", "seconds": 1.23456, "detail": "Approved; saved as x.md"},
                       {"node": "something_new", "seconds": 2, "detail": "Completed"}])
    assert rows == [{"Step": "Analyst", "Time (s)": 0.0, "What happened": "Extracted 3 requirements; industry: banking"},
                    {"Step": "Save", "Time (s)": 1.23, "What happened": "Approved; saved as x.md"},
                    {"Step": "Something New", "Time (s)": 2.0, "What happened": "Completed"}]
