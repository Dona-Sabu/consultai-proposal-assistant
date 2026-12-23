"""Drive the Streamlit interface headlessly (demo mode, no model needed)."""
from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from consultai import tools
from consultai.agents import REVIEW_RULES
from consultai.presentation import MODEL_REVIEW_LABEL

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
BANK = "We want to move our bank's monthly regulatory reports to the cloud."
PAST_FAILURE = "A home goods retailer wants to replace its online shop with a new commerce platform in six months, before the holiday season."
EXAMPLES = ["Bank reports to the cloud", "Insurance claims intake", "Past failure as a lesson", "Vague request",
            "No matching project"]
TABS = ["Proposal", "Sources", "Review", "Pipeline"]


@pytest.fixture(autouse=True)
def drafts_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)


def open_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def run_app(text: str, at: AppTest | None = None) -> AppTest:
    at = at or open_app()
    at.text_area[0].set_value(text).run()
    at.button[0].click().run()
    assert not at.exception
    return at


def table(at: AppTest, column: str):
    """The displayed table that has the given column.

    Plain tables, not st.dataframe: that grid is drawn on a canvas and renders at zero width inside a hidden tab."""
    for frame in at.table:
        if column in frame.value.columns:
            return frame.value
    raise AssertionError(f"no table with a {column!r} column")


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def sidebar_text(at: AppTest) -> str:
    return " | ".join([m.value for m in at.sidebar.markdown] + [c.value for c in at.sidebar.caption])


# ------------------------------------------------------------------ first view
def test_the_first_view_is_ready_to_run_with_the_first_example():
    at = open_app()
    assert at.title[0].value == "ConsultAI proposal assistant"
    assert at.radio[0].options == EXAMPLES and at.radio[0].value == EXAMPLES[0]
    assert at.text_area[0].value.startswith("We want to move our bank's")
    assert not at.button[0].disabled and not at.tabs


def test_demo_mode_says_what_is_real_and_what_is_a_stand_in():
    notice = next(i.value for i in open_app().info if "Demo mode" in i.value)
    assert "stand-in" in notice and "run for real" in notice


def test_choosing_an_example_fills_in_the_request():
    at = open_app()
    at.radio[0].set_value("Vague request").run()
    assert at.text_area[0].value == "make us digital"


def test_the_button_is_disabled_for_an_empty_request():
    at = open_app()
    at.text_area[0].set_value("").run()
    assert at.button[0].disabled


# ------------------------------------------------------------------ an approved draft
def test_an_approved_draft_has_a_verdict_figures_and_four_tabs(tmp_path):
    at = run_app(BANK)
    assert any("Approved" in s.value for s in at.success)
    figures = metrics(at)
    assert {k: figures[k] for k in ("Sources found", "Draft attempts", "Checks passed")} == {
        "Sources found": "2", "Draft attempts": "1", "Checks passed": "7 of 7"}
    assert figures["Time"].endswith(" s")
    assert [t.label for t in at.tabs] == TABS
    assert any("[cs-001]" in m.value for m in at.markdown)
    assert len(list(tmp_path.iterdir())) == 1


def test_the_sources_tab_lists_what_the_writer_was_given():
    frame = table(run_app(BANK), "Title")
    assert list(frame["ID"]) == ["cs-001", "cs-002"]
    assert list(frame.columns) == ["ID", "Title", "Type", "Status", "Outcome", "Score"]


def test_the_review_tab_lists_every_check_and_all_pass():
    frame = table(run_app(BANK), "Check")
    assert list(frame["Check"]) == list(REVIEW_RULES) + [MODEL_REVIEW_LABEL]
    assert set(frame["Result"]) == {"Passed"}


def test_the_pipeline_tab_shows_each_step_with_what_it_did():
    frame = table(run_app(BANK), "Step")
    assert list(frame["Step"]) == ["Analyst", "Research", "Writer", "Reviewer", "Save"]
    assert "Found 2 matching documents (best: cs-001" in frame["What happened"][1]
    assert frame["What happened"][4].startswith("Approved; saved as ")


def test_the_proposal_can_be_downloaded_as_markdown():
    at = run_app(BANK)
    buttons = at.get("download_button")
    assert len(buttons) == 1 and buttons[0].proto.label == "Download as Markdown"


# ------------------------------------------------------------------ the reviewer catching a problem
def test_a_failed_project_cited_as_a_success_is_caught_and_needs_human_review():
    at = run_app(PAST_FAILURE)
    assert any("Needs human review" in w.value for w in at.warning)
    assert not any("Approved" in s.value for s in at.success)
    assert metrics(at)["Draft attempts"] == "2" and metrics(at)["Checks passed"] == "6 of 7"
    review = table(at, "Check")
    failed = review[review["Result"] == "Failed"]
    assert len(failed) == 1 and "cs-004" in failed["Detail"].iloc[0]
    assert list(table(at, "Step")["Step"]) == ["Analyst", "Research", "Writer", "Reviewer", "Writer", "Reviewer", "Save"]
    page = " ".join(m.value for m in at.markdown)
    assert "Reviewer notes (unresolved)" in page and "cs-004" in page


# ------------------------------------------------------------------ other outcomes
def test_a_vague_request_shows_questions_and_no_draft():
    at = run_app("make us digital")
    assert any("too vague" in i.value for i in at.info)
    page = " ".join(m.value for m in at.markdown)
    assert "Which systems or processes are in scope?" in page and "DEMO MODE" not in page
    assert not at.tabs and not at.get("download_button")
    assert list(table(at, "Step")["Step"]) == ["Analyst"]


def test_a_request_with_no_matching_project_says_so():
    at = run_app("design a rocket engine for a satellite launch")
    assert metrics(at)["Sources found"] == "0"
    assert any("No similar past project found" in i.value for i in at.info)
    assert any("Approved" in s.value for s in at.success)


def test_an_error_is_shown_as_a_message_not_a_stack_trace(monkeypatch):
    async def failing(request, llm):
        raise RuntimeError("the model server is down")
        yield  # makes this an async generator

    monkeypatch.setattr("consultai.agents.stream", failing)
    at = run_app(BANK)
    assert not at.exception and not at.tabs
    assert any("the model server is down" in e.value for e in at.error)


# ------------------------------------------------------------------ results stay on screen
def test_the_result_stays_visible_when_another_example_is_chosen_and_names_its_request():
    at = run_app(BANK)
    at.radio[0].set_value("Vague request").run()
    assert any("Approved" in s.value for s in at.success)
    assert any("monthly regulatory reports" in c.value for c in at.caption)


def test_a_new_draft_replaces_the_previous_result():
    at = run_app(BANK)
    run_app("make us digital", at)
    assert not at.success and not at.tabs and any("too vague" in i.value for i in at.info)


# ------------------------------------------------------------------ sidebar and settings
def _toggle_value(monkeypatch, provider):
    if provider is None:
        monkeypatch.delenv("CONSULTAI_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("CONSULTAI_PROVIDER", provider)
    return open_app().toggle[0].value


def test_demo_mode_is_on_when_nothing_is_configured(monkeypatch):
    assert _toggle_value(monkeypatch, None) is True


def test_demo_mode_follows_the_provider_setting(monkeypatch):
    assert _toggle_value(monkeypatch, "demo") is True
    for provider in ("openai_compat", "anthropic", "groq", "gemini"):
        assert _toggle_value(monkeypatch, provider) is False, provider


def test_an_empty_provider_setting_means_demo_mode_too(monkeypatch):
    assert _toggle_value(monkeypatch, "") is True


def test_sidebar_shows_the_hosted_models_default_not_the_local_one(monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "groq")
    text = sidebar_text(open_app())
    assert "llama-3.3-70b-versatile" in text and "qwen2.5" not in text


def test_sidebar_says_when_a_required_model_name_is_missing(monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "gemini")
    assert "not set" in sidebar_text(open_app())


def test_sidebar_shows_the_knowledge_base_and_the_rate_card_status():
    text = sidebar_text(open_app())
    assert "15 synthetic documents" in text and "rc-2026" in text and "2027-12-31" in text


def test_sidebar_warns_when_the_rate_card_has_expired(monkeypatch):
    monkeypatch.setattr(tools, "_today", lambda: date(2028, 6, 1))
    at = open_app()
    assert any("expired" in w.value.lower() for w in at.sidebar.warning)


def test_the_header_names_the_pipeline_and_the_data_policy():
    at = open_app()
    assert any("synthetic" in c.value for c in at.caption)


# ------------------------------------------------------------------ how the tables read
def test_times_and_scores_are_shown_with_two_decimals():
    at = run_app(BANK)
    for value in table(at, "Step")["Time (s)"]:
        assert isinstance(value, str) and len(value.split(".")[1]) == 2, value
    for value in table(at, "Title")["Score"]:
        assert isinstance(value, str) and len(value.split(".")[1]) == 2, value


def test_the_score_in_the_sources_table_matches_the_score_in_the_pipeline_text():
    at = run_app(BANK)
    best = table(at, "Title")["Score"].iloc[0]
    assert f"score {best}" in table(at, "Step")["What happened"].iloc[1]


def test_review_results_keep_their_plain_text_when_highlighted():
    """The Failed row is coloured for people; the table text itself must stay readable and testable."""
    frame = table(run_app(PAST_FAILURE), "Check")
    assert set(frame["Result"]) == {"Passed", "Failed"}
    assert frame[frame["Result"] == "Failed"]["Detail"].str.contains("cs-004").all()
