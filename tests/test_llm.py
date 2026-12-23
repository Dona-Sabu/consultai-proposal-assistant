"""The model layer: both backends, the settings, and reading malformed model output.

Tests marked (guard) pass on the current code and protect behaviour that must keep working.
The others reproduce a real problem and must FAIL until it is fixed.
"""
import types

import httpx
import pytest

from consultai import llm
from consultai.api import app
from consultai.llm import AnthropicLLM, OpenAICompatLLM, as_bool, extract_json, get_llm


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("CONSULTAI_PROVIDER", "CONSULTAI_MODEL", "CONSULTAI_BASE_URL", "CONSULTAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def fake_server(monkeypatch, handler):
    """Make OpenAICompatLLM talk to `handler` instead of the network."""
    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


# ------------------------------------------------------------------ as_bool (guard)
@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), (None, False), (0, False), (1, True),
    ("true", True), ("  TRUE ", True), ("yes", True), ("false", False), ("no", False), ("", False), ("maybe", False),
])
def test_as_bool_guard(value, expected):
    assert as_bool(value) is expected


# ------------------------------------------------------------------ as_list (new helper)
@pytest.mark.parametrize("value,expected", [
    (None, []), ("", []), ("  ", []), ("one thing", ["one thing"]),
    (["a", "b"], ["a", "b"]), (["a", None, "", "b"], ["a", "b"]), ([1, 2], ["1", "2"]), (5, ["5"]),
])
def test_as_list_turns_irregular_model_values_into_a_list_of_strings(value, expected):
    from consultai.llm import as_list  # lazy import: only these tests fail until it exists
    assert as_list(value) == expected


# ------------------------------------------------------------------ extract_json
@pytest.mark.parametrize("text,expected", [
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Sure! Here you go: {"a": 1} Hope that helps.', {"a": 1}),
    ('{"a": [1, 2,], "b": 1,}', {"a": [1, 2], "b": 1}),
    ('{"a": {"b": [1, {"c": 2}]}}', {"a": {"b": [1, {"c": 2}]}}),
    ('{"a": "}{ not a brace"}', {"a": "}{ not a brace"}),
], ids=["fence", "prose-around", "trailing-commas", "nested", "braces-in-string"])
def test_extract_json_guard(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["no json here", "", '{"vague": false, "questions": [ {"q": 1} '],
                         ids=["no-json", "empty", "truncated"])
def test_extract_json_raises_value_error_when_there_is_nothing_usable_guard(text):
    with pytest.raises(ValueError):
        extract_json(text)


def test_extract_json_skips_curly_words_in_the_prose_before_the_json():
    assert extract_json('Use {curly} braces like so: {"vague": false}') == {"vague": False}


def test_extract_json_does_not_corrupt_text_inside_strings():
    assert extract_json('{"issues": ["fix the table, ]"]}') == {"issues": ["fix the table, ]"]}


def test_extract_json_returns_the_first_object_when_the_model_sends_two():
    assert extract_json('{"a": 1} and then {"b": 2}') == {"a": 1}


# ------------------------------------------------------------------ OpenAI-compatible backend
async def test_openai_backend_sends_the_right_request_and_returns_the_text_guard(monkeypatch):
    seen = {}

    def handler(request: httpx.Request):
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        seen["body"] = __import__("json").loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    fake_server(monkeypatch, handler)
    out = await OpenAICompatLLM("http://localhost:11434/v1", "qwen-test", "key-1").complete("be brief", "hi")
    assert out == "hello"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions" and seen["auth"] == "Bearer key-1"
    assert seen["body"]["model"] == "qwen-test"
    assert seen["body"]["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


def test_openai_backend_handles_a_trailing_slash_in_the_base_url_guard():
    assert OpenAICompatLLM("http://x/v1/", "m").url == "http://x/v1/chat/completions"


async def test_openai_backend_http_error_is_a_provider_error_guard(monkeypatch):
    fake_server(monkeypatch, lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(httpx.HTTPStatusError) as err:
        await OpenAICompatLLM("http://x/v1", "m").complete("s", "u")
    assert isinstance(err.value, llm.PROVIDER_ERRORS)


async def test_openai_backend_reply_without_choices_is_a_clear_value_error(monkeypatch):
    fake_server(monkeypatch, lambda request: httpx.Response(200, json={"error": "model 'x' not found"}))
    with pytest.raises(ValueError, match="unexpected reply"):
        await OpenAICompatLLM("http://x/v1", "m").complete("s", "u")


async def test_openai_backend_null_content_becomes_empty_text(monkeypatch):
    fake_server(monkeypatch, lambda request: httpx.Response(200, json={"choices": [{"message": {"content": None}}]}))
    assert await OpenAICompatLLM("http://x/v1", "m").complete("s", "u") == ""


# ------------------------------------------------------------------ Claude backend (guard)
async def test_claude_backend_passes_system_and_model_and_joins_only_text_blocks():
    calls = {}

    class Messages:
        async def create(self, **kwargs):
            calls.update(kwargs)
            return types.SimpleNamespace(content=[
                types.SimpleNamespace(type="text", text="Hello "),
                types.SimpleNamespace(type="tool_use", text="IGNORED"),
                types.SimpleNamespace(type="text", text="world"),
            ])

    backend = AnthropicLLM("claude-test", "sk-test")
    backend.client = types.SimpleNamespace(messages=Messages())
    assert await backend.complete("be brief", "hi") == "Hello world"
    assert calls["model"] == "claude-test" and calls["system"] == "be brief"
    assert calls["messages"] == [{"role": "user", "content": "hi"}]


# ------------------------------------------------------------------ settings (guard)
def test_defaults_point_at_a_local_ollama(clean_env):
    backend = get_llm()
    assert isinstance(backend, OpenAICompatLLM)
    assert backend.url == "http://localhost:11434/v1/chat/completions" and backend.model == "qwen2.5:14b"


def test_env_settings_override_the_defaults(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_BASE_URL", "http://gpu-box:8000/v1")
    monkeypatch.setenv("CONSULTAI_MODEL", "llama-x")
    backend = get_llm()
    assert backend.url == "http://gpu-box:8000/v1/chat/completions" and backend.model == "llama-x"


def test_claude_provider_needs_a_key(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "anthropic")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_llm()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert isinstance(get_llm(), AnthropicLLM)


def test_unknown_provider_is_rejected(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "nonsense")
    with pytest.raises(RuntimeError, match="Unknown CONSULTAI_PROVIDER"):
        get_llm()


@pytest.mark.parametrize("provider,fragment", [("nonsense", "Unknown CONSULTAI_PROVIDER"), ("anthropic", "ANTHROPIC_API_KEY")])
async def test_misconfigured_provider_gives_503_from_the_api_guard(clean_env, monkeypatch, provider, fragment):
    monkeypatch.setenv("CONSULTAI_PROVIDER", provider)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/draft", json={"request": "Move our bank reports to the cloud please"})
    assert resp.status_code == 503 and fragment in resp.json()["detail"]


# ------------------------------------------------------------------ demo provider
def test_demo_provider_returns_the_stand_in_model(clean_env, monkeypatch):
    from consultai.demo_llm import DemoLLM
    monkeypatch.setenv("CONSULTAI_PROVIDER", "demo")
    assert isinstance(get_llm(), DemoLLM)


async def test_api_serves_a_labelled_demo_draft_when_the_provider_is_demo(clean_env, monkeypatch, tmp_path):
    from consultai import tools
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    monkeypatch.setenv("CONSULTAI_PROVIDER", "demo")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/draft", json={"request": "Move our bank's monthly regulatory reports to the cloud."})
    body = resp.json()
    assert resp.status_code == 200 and body["status"] == "approved"
    assert "DEMO MODE" in body["draft"] and body["sources"][0]["doc_id"] == "cs-001"
