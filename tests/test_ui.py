"""Drive the Streamlit screen headlessly (demo mode, no model needed)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def run_app(text: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.text_area[0].set_value(text).run()
    at.button[0].click().run()
    return at


def test_bank_request_shows_draft_sources_and_approval(tmp_path, monkeypatch):
    from consultai import tools
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    at = run_app("We want to move our bank's monthly regulatory reports to the cloud.")
    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "DEMO MODE" in page and "[cs-001]" in page
    assert any("Approved" in s.value for s in at.success)
    assert any("cs-001" in m.value for m in at.markdown)


def test_vague_request_shows_questions_and_no_draft(tmp_path, monkeypatch):
    from consultai import tools
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    at = run_app("make us digital")
    assert not at.exception
    assert any("too vague" in i.value for i in at.info)
    assert not any("DEMO MODE" in m.value for m in at.markdown)


def test_button_disabled_for_empty_request():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area[0].set_value("").run()
    assert at.button[0].disabled


def _toggle_value(monkeypatch, provider):
    if provider is None:
        monkeypatch.delenv("CONSULTAI_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("CONSULTAI_PROVIDER", provider)
    return AppTest.from_file(APP, default_timeout=60).run().toggle[0].value


def test_demo_mode_is_on_when_nothing_is_configured(monkeypatch):
    assert _toggle_value(monkeypatch, None) is True


def test_demo_mode_follows_the_provider_setting(monkeypatch):
    assert _toggle_value(monkeypatch, "demo") is True
    assert _toggle_value(monkeypatch, "openai_compat") is False
    assert _toggle_value(monkeypatch, "anthropic") is False
