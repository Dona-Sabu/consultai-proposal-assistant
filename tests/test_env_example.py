"""The example settings file is what a new user copies, so it must be safe and complete."""
from dotenv import dotenv_values

from consultai.paths import ROOT

EXAMPLE = ROOT / ".env.example"


def test_copying_the_example_unchanged_gives_demo_mode_and_no_stale_model_name():
    values = dotenv_values(EXAMPLE)
    assert values["CONSULTAI_PROVIDER"] == "demo"
    # An active local model name or base URL would be sent to a hosted provider and fail with "model not found".
    assert "CONSULTAI_MODEL" not in values and "CONSULTAI_BASE_URL" not in values


def test_every_key_in_the_example_is_an_obvious_placeholder():
    values = dotenv_values(EXAMPLE)
    keys = {k: v for k, v in values.items() if k.endswith("_KEY")}
    assert set(keys) >= {"GROQ_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"}
    assert set(keys.values()) == {"your-key-here"}


def test_the_example_documents_every_provider():
    text = EXAMPLE.read_text()
    for provider in ("openai_compat", "groq", "gemini", "anthropic", "demo"):
        assert provider in text
    assert "console.groq.com/keys" in text and "aistudio.google.com/apikey" in text
