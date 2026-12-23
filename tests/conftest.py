"""Keep every test independent of the developer's own settings.

consultai.llm loads .env when it is imported, so a real provider and key in .env would
otherwise leak into the tests and make them call a real service. Each test starts with
no provider settings and sets what it needs.
"""
import pytest

PROVIDER_SETTINGS = (
    "CONSULTAI_PROVIDER", "CONSULTAI_MODEL", "CONSULTAI_BASE_URL", "CONSULTAI_API_KEY",
    "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY",
)


@pytest.fixture(autouse=True)
def no_provider_settings(monkeypatch):
    for name in PROVIDER_SETTINGS:
        monkeypatch.delenv(name, raising=False)
