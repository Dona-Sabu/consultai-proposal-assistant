"""Small models send irregular JSON. The agents must handle it without crashing.

Every test sends a raw string, exactly as a real model might.
"""
import pytest

from consultai import tools
from consultai.agents import run
from fakes import RoleLLM

REQ = "We want to move our bank's monthly regulatory reports to the cloud."


def analyst(**fields):
    parts = {"vague": "false", "questions": "[]", "requirements": '["Move 40 reports"]', "industry": '"banking"'}
    parts.update({k: v for k, v in fields.items()})
    return "{" + ", ".join(f'"{k}": {v}' for k, v in parts.items()) + "}"


@pytest.fixture(autouse=True)
def drafts_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)


# ---------------------------------------------------------------- Analyst output
async def test_null_lists_from_the_analyst_do_not_crash():
    out = await run(REQ, RoleLLM(analyst(questions="null", requirements="null", industry="null")))
    assert out["requirements"] == [] and out["questions"] == [] and out["draft"]


async def test_a_single_string_requirement_stays_one_requirement():
    out = await run(REQ, RoleLLM(analyst(requirements='"Move the reports"')))
    assert out["requirements"] == ["Move the reports"]


async def test_an_industry_sent_as_a_list_does_not_crash():
    out = await run(REQ, RoleLLM(analyst(industry='["banking"]')))
    assert out["industry"] is None and out["draft"]


async def test_industry_names_are_read_case_insensitively():
    out = await run(REQ, RoleLLM(analyst(industry='"Banking"')))
    assert out["industry"] == "banking"


async def test_a_clean_analyst_reply_still_works_guard():
    out = await run(REQ, RoleLLM(analyst()))
    assert out["requirements"] == ["Move 40 reports"] and out["industry"] == "banking" and out["approved"]


# ---------------------------------------------------------------- Reviewer output
async def test_null_issues_from_the_reviewer_mean_no_issues():
    out = await run(REQ, RoleLLM(analyst(), reviewer='{"issues": null}'))
    assert out["issues"] == [] and out["approved"] is True


async def test_a_single_string_issue_is_one_issue_not_one_per_letter():
    out = await run(REQ, RoleLLM(analyst(), reviewer='{"issues": "Risks section is missing"}'))
    assert out["issues"] == ["Risks section is missing"]


async def test_a_broken_model_server_is_not_hidden_by_the_reviewer():
    """If the model call itself fails, that must surface; it must not look like 'reviewer said nothing'."""
    llm = RoleLLM(analyst(), reviewer=ValueError("unexpected reply from model server"))
    with pytest.raises(ValueError, match="unexpected reply"):
        await run(REQ, llm)
