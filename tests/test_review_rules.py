"""The Reviewer's rewrite decision and the list of rules shown in the interface."""
import pytest

from consultai import agents
from consultai.agents import REVIEW_RULES, should_revise


@pytest.mark.parametrize("issues,drafts,max_revisions,expected", [
    ([], 1, 1, False),
    (None, 1, 1, False),
    (["problem"], 1, 1, True),     # first draft, one rewrite allowed
    (["problem"], 2, 1, False),    # the rewrite was already used
    (["problem"], 1, 0, False),    # rewrites switched off (evaluation with the loop off)
    (["problem"], 2, 2, True),
    (["problem"], 3, 2, False),
])
def test_should_revise_follows_the_rewrite_limit(monkeypatch, issues, drafts, max_revisions, expected):
    monkeypatch.setattr(agents, "MAX_REVISIONS", max_revisions)
    assert should_revise(issues, drafts) is expected


def test_the_review_rules_shown_in_the_interface_are_the_six_deterministic_checks():
    assert len(REVIEW_RULES) == len(set(REVIEW_RULES)) == 6
    assert all(rule.strip() and not rule.endswith(".") for rule in REVIEW_RULES)


# ------------------------------------------------------------------ per-rule results
from consultai.agents import RULES, check_draft, review_draft, run  # noqa: E402
from fakes import FakeLLM  # noqa: E402

FOUND = [{"doc_id": "cs-001", "status": "completed", "outcome": "success"}]
DEPRECATED = {"doc_id": "svc-002", "status": "deprecated", "outcome": ""}
FAILED = {"doc_id": "cs-004", "status": "stopped", "outcome": "failed"}
EXPIRED = {"id": "rc-2026", "status": "expired", "valid_until": "2027-12-31"}


def test_rules_have_unique_keys_and_the_labels_shown_in_the_interface():
    keys = [key for key, _ in RULES]
    assert len(keys) == len(set(keys)) == 6
    assert tuple(label for _, label in RULES) == REVIEW_RULES


def test_review_draft_returns_every_rule_even_when_nothing_is_wrong():
    result = review_draft("Like [cs-001]. Risk: delays [cs-001].", FOUND, None)
    assert list(result) == [key for key, _ in RULES]
    assert all(issues == [] for issues in result.values())


@pytest.mark.parametrize("draft,matches,rate_card,rule", [
    ("We will do it.", FOUND, None, "cites_a_source"),
    ("Rates only [rc-2026].", FOUND, None, "cites_a_source"),
    ("Like [cs-001] and [cs-999].", FOUND, None, "sources_are_real"),
    ("No similar past project found, but based on [cs-001].", [], None, "sources_are_real"),
    ("Offer [svc-002] and [cs-001].", FOUND + [DEPRECATED], None, "no_deprecated"),
    ("Our proven win [cs-004].", FOUND + [FAILED], None, "failed_as_lesson"),
    ("We will do it.", [], None, "says_no_match"),
    ("Like [cs-001]. Rates [rc-2026] at $750 per day.", FOUND, EXPIRED, "rate_validity"),
])
def test_each_problem_is_reported_under_its_own_rule_and_no_other(draft, matches, rate_card, rule):
    result = review_draft(draft, matches, rate_card)
    assert result[rule], f"{rule} should have flagged the draft"
    assert [key for key, issues in result.items() if issues] == [rule]


def test_check_draft_is_the_flattened_review():
    draft = "Our proven win [cs-004] and [cs-999]."
    matches = FOUND + [FAILED]
    flat = [issue for issues in review_draft(draft, matches, EXPIRED).values() for issue in issues]
    assert flat and check_draft(draft, matches, EXPIRED) == flat


async def test_the_run_keeps_per_rule_results_and_the_model_issues_separately(tmp_path, monkeypatch):
    from consultai import tools
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    analyst = {"vague": False, "questions": [], "requirements": ["x"], "industry": "banking"}
    bad = "We will move the reports."
    out = await run("Move our bank's regulatory reports to the cloud.", FakeLLM(analyst, [bad, bad], [["Missing risks"], ["Missing risks"]]))
    assert set(out["rule_issues"]) == {key for key, _ in RULES}
    assert out["rule_issues"]["cites_a_source"] and out["model_issues"] == ["Missing risks"]
    assert out["issues"] == [i for v in out["rule_issues"].values() for i in v] + out["model_issues"]
