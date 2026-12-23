"""The rate card has a validity period. Drafts must not present expired rates as current."""
import json
from datetime import date

import pytest
from mcp import Client

from consultai import evaluation, tools
from consultai.agents import WRITER, check_draft, run
from consultai.demo_llm import DemoLLM
from consultai.mcp_server import mcp
from consultai.tools import get_rate_card
from fakes import FakeLLM

REQ = "We want to move our bank's monthly regulatory reports to the cloud."
ANALYST = {"vague": False, "questions": [], "requirements": ["Move 40 reports"], "industry": "banking"}
EXPIRED_ON = date(2028, 6, 1)


@pytest.fixture(autouse=True)
def drafts_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)


# ------------------------------------------------------------------ the card and its dates
def test_shipped_card_has_the_new_id_and_a_validity_period():
    card = get_rate_card(today=date(2026, 12, 23))
    assert card["id"] == "rc-2026" and tools.RATE_CARD_ID == "rc-2026"
    assert (card["valid_from"], card["valid_until"]) == ("2026-01-01", "2027-12-31")
    assert card["status"] == "current" and "warning" not in card
    assert card["rates"]["Solution architect"] == 1300 and len(card["rates"]) == 8


def test_only_one_rate_card_is_shipped_and_the_expired_file_is_gone():
    names = sorted(p.name for p in tools.DATA_DIR.glob("ratecard-*.md"))
    assert names == ["ratecard-2026.md"]


@pytest.mark.parametrize("today,status", [
    (date(2025, 12, 31), "not_yet_valid"),
    (date(2026, 1, 1), "current"),
    (date(2027, 12, 31), "current"),
    (date(2028, 1, 1), "expired"),
])
def test_status_follows_the_dates_including_both_boundaries(today, status):
    assert get_rate_card(today=today)["status"] == status


def test_an_expired_card_still_returns_its_rates_with_a_warning_naming_the_date():
    card = get_rate_card(today=EXPIRED_ON)
    assert card["status"] == "expired" and "2027-12-31" in card["warning"] and card["rates"]


def test_a_card_that_is_not_yet_valid_warns_with_its_start_date():
    assert "2026-01-01" in get_rate_card(today=date(2025, 6, 1))["warning"]


def test_today_defaults_to_the_real_clock(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: date(2030, 1, 1))
    assert get_rate_card()["status"] == "expired"


def test_the_validity_sentence_lives_only_in_the_header():
    rules = get_rate_card(today=date(2026, 12, 23))["rules"]
    assert rules and not any("valid until" in r.lower() or "2025" in r for r in rules)


def test_a_card_without_validity_dates_is_a_clear_error(tmp_path, monkeypatch):
    bad = tmp_path / "card.md"
    bad.write_text("---\nid: rc-9\ntitle: x\ntype: rate_card\nyear: 2026\n---\n| Role | Rate per day |\n|---|---|\n| Engineer | 750 |\n")
    monkeypatch.setattr(tools, "RATE_CARD_FILE", bad)
    with pytest.raises(ValueError, match="valid_from"):
        get_rate_card()


async def test_the_mcp_tool_exposes_the_validity_fields():
    async with Client(mcp) as client:
        result = await client.call_tool("get_rate_card", {})
    data = result.structured_content or json.loads(result.content[0].text)
    assert {"id", "valid_from", "valid_until", "status"} <= set(data)


def test_the_scorer_uses_the_same_card_id():
    assert evaluation.RATE_CARD == tools.RATE_CARD_ID


# ------------------------------------------------------------------ reviewer rule
M = [{"doc_id": "cs-001", "status": "completed", "outcome": "success"}]
EXPIRED = {"id": "rc-2026", "status": "expired", "valid_until": "2027-12-31", "warning": "expired on 2027-12-31"}
CURRENT = {"id": "rc-2026", "status": "current"}
QUOTES = "Like [cs-001]. Team and effort use the rate card [rc-2026]: 3 engineers at 750 per day."


def test_reviewer_flags_quoted_rates_that_are_not_marked_expired():
    issues = check_draft(QUOTES, M, EXPIRED)
    assert any("expired" in i.lower() and "rate card" in i.lower() for i in issues)


def test_reviewer_accepts_quoted_rates_that_say_they_are_expired():
    ok = QUOTES + " The rate card expired on 2027-12-31, so these figures are indicative only."
    assert check_draft(ok, M, EXPIRED) == []


def test_reviewer_does_not_flag_a_draft_that_quotes_no_rates():
    assert check_draft("Like [cs-001]. This draft contains no pricing.", M, EXPIRED) == []


def test_reviewer_does_not_flag_current_rates():
    assert check_draft(QUOTES, M, CURRENT) == []


def test_rates_that_are_not_yet_valid_are_flagged_too():
    assert check_draft(QUOTES, M, {**EXPIRED, "status": "not_yet_valid"})


def test_reviewer_without_rate_information_applies_only_the_other_rules():
    assert check_draft(QUOTES, M) == []


def test_the_expired_2025_card_id_is_no_longer_accepted():
    issues = check_draft("Like [cs-001]. Rates [rc-2025].", M, CURRENT)
    assert any("rc-2025" in i for i in issues)


# ------------------------------------------------------------------ the whole run
class Capture(FakeLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []

    async def complete(self, system, user):
        self.prompts.append((system.split()[0].split(":")[1].strip("."), user))
        return await super().complete(system, user)


async def test_the_writer_is_told_when_the_rate_card_is_expired(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: EXPIRED_ON)
    llm = Capture(ANALYST, ["Like [cs-001]. Risk: delays [cs-001]."], [[]])
    await run(REQ, llm)
    prompt = next(user for role, user in llm.prompts if role == "WRITER")
    assert '"status": "expired"' in prompt and "2027-12-31" in prompt
    assert "warning" in WRITER.lower()


async def test_expired_rates_quoted_without_a_notice_cause_one_rewrite(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: EXPIRED_ON)
    bad = "Like [cs-001]. Risk: delays [cs-001]. Rates [rc-2026] per day, with contingency."
    good = bad + " The rate card expired on 2027-12-31; figures are indicative only."
    llm = FakeLLM(ANALYST, [bad, good], [[], []])
    out = await run(REQ, llm)
    assert llm.calls.count("WRITER") == 2 and out["approved"] and out["draft"] == good


async def test_the_demo_model_states_that_expired_rates_are_indicative(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: EXPIRED_ON)
    out = await run(REQ, DemoLLM())
    assert out["approved"] and "expired" in out["draft"].lower()


async def test_the_demo_model_adds_no_expiry_notice_while_the_card_is_current(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: date(2026, 12, 23))
    out = await run(REQ, DemoLLM())
    assert out["approved"] and "expired" not in out["draft"].lower() and "[rc-2026]" in out["draft"]
