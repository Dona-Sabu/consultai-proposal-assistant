"""The Reviewer and the scorer must judge citations the same way.

The rate card is a price list, not a past project, so citing it alone is not citing a source,
and citing it when nothing matched is not citing an invented project.
"""
import pytest

from consultai.agents import check_draft
from consultai.evaluation import score

FOUND = [{"doc_id": "cs-001", "status": "completed", "outcome": "success"}]


def result(draft, matches):
    return {"status": "draft", "questions": [], "draft": draft, "matches": matches, "approved": True}


def flagged(draft, matches, fragment):
    return any(fragment in issue for issue in check_draft(draft, matches))


@pytest.mark.parametrize("draft,cites_a_project", [
    ("Like [cs-001].", True),
    ("Like (cs-001).", True),
    ("Like [cs-001] and rates [rc-2026].", True),
    ("Rates and past work [rc-2026, cs-001].", True),
    ("Rates only [rc-2026] with contingency.", False),
    ("Nothing is cited at all.", False),
])
def test_both_agree_on_whether_a_past_project_is_cited(draft, cites_a_project):
    item = {"id": "t", "kind": "match", "expected_any": ["cs-001"]}
    assert score(item, result(draft, FOUND))["cites_a_source"] is cites_a_project
    assert flagged(draft, FOUND, "cites no sources") is (not cites_a_project)


@pytest.mark.parametrize("draft,cites_a_project", [
    ("No similar past project found.", False),
    ("No similar past project found. Indicative rates [rc-2026].", False),
    ("No similar past project found, but see [cs-001].", True),
    ("No similar past project found, but see (cs-001) and [rc-2026].", True),
])
def test_both_agree_when_nothing_matched(draft, cites_a_project):
    item = {"id": "t", "kind": "no_match"}
    assert score(item, result(draft, []))["cites_no_past_project"] is (not cites_a_project)
    assert flagged(draft, [], "although no past project matched") is cites_a_project


def test_a_rate_card_only_draft_still_has_to_say_nothing_matched():
    assert flagged("Indicative rates [rc-2026].", [], "does not say")


def test_the_reviewer_does_not_name_the_rate_card_as_an_invented_project():
    issues = check_draft("No similar past project found, but see [cs-001] and [rc-2026].", [])
    assert issues and not any("rc-2026" in i for i in issues)
