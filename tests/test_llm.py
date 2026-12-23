"""The model layer: both backends, the settings, and reading malformed model output.

Tests marked (guard) pass on the current code and protect behaviour that must keep working.
The others reproduce a real problem and must FAIL until it is fixed.
"""
import json
import types

import httpx
import pytest

from consultai import llm
from consultai.api import app
from consultai.llm import AnthropicLLM, OpenAICompatLLM, as_bool, extract_json, get_llm
from fakes import mock_http as fake_server

# Captured before any test patches httpx, so the API tests can still build their own client.
REAL_CLIENT = httpx.AsyncClient


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("CONSULTAI_PROVIDER", "CONSULTAI_MODEL", "CONSULTAI_BASE_URL", "CONSULTAI_API_KEY",
                 "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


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
        seen["body"] = json.loads(request.content)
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
def test_openai_compat_defaults_point_at_a_local_ollama(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "openai_compat")
    backend = get_llm()
    assert isinstance(backend, OpenAICompatLLM)
    assert backend.url == "http://localhost:11434/v1/chat/completions" and backend.model == "qwen2.5:14b"


def test_env_settings_override_the_defaults(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "openai_compat")
    monkeypatch.setenv("CONSULTAI_BASE_URL", "http://gpu-box:8000/v1")
    monkeypatch.setenv("CONSULTAI_MODEL", "llama-x")
    backend = get_llm()
    assert backend.url == "http://gpu-box:8000/v1/chat/completions" and backend.model == "llama-x"


def test_claude_provider_needs_a_key_and_a_model_name(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "anthropic")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_llm()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with pytest.raises(RuntimeError, match="CONSULTAI_MODEL"):  # the local default must never be sent to Claude
        get_llm()
    monkeypatch.setenv("CONSULTAI_MODEL", "claude-test")
    backend = get_llm()
    assert isinstance(backend, AnthropicLLM) and backend.model == "claude-test"


def test_unknown_provider_is_rejected(clean_env, monkeypatch):
    monkeypatch.setenv("CONSULTAI_PROVIDER", "nonsense")
    with pytest.raises(RuntimeError, match="Unknown CONSULTAI_PROVIDER"):
        get_llm()


@pytest.mark.parametrize("provider,fragment", [("nonsense", "Unknown CONSULTAI_PROVIDER"), ("anthropic", "ANTHROPIC_API_KEY"),
                                            ("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY")])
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


# ------------------------------------------------------------------ hosted providers: Groq and Gemini
GROQ_KEY = "fake-groq-key-for-tests"
GEMINI_KEY = "fake-gemini-key-for-tests"
LOCAL_KEY = "key-not-secret-123"


def provider_env(monkeypatch, provider, **settings):
    monkeypatch.setenv("CONSULTAI_PROVIDER", provider)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)


def test_groq_builds_a_client_for_the_groq_endpoint(monkeypatch):
    provider_env(monkeypatch, "groq", GROQ_API_KEY=GROQ_KEY)
    backend = get_llm()
    assert isinstance(backend, OpenAICompatLLM)
    assert backend.url == "https://api.groq.com/openai/v1/chat/completions"
    assert backend.model == "llama-3.3-70b-versatile" and backend.api_key == GROQ_KEY


def test_groq_model_can_be_chosen(monkeypatch):
    provider_env(monkeypatch, "groq", GROQ_API_KEY=GROQ_KEY, CONSULTAI_MODEL="llama-3.1-8b-instant")
    assert get_llm().model == "llama-3.1-8b-instant"


def test_groq_without_its_key_says_where_to_get_one(monkeypatch):
    provider_env(monkeypatch, "groq", GEMINI_API_KEY=GEMINI_KEY, CONSULTAI_API_KEY="other", ANTHROPIC_API_KEY="other")
    with pytest.raises(RuntimeError) as err:
        get_llm()
    assert "GROQ_API_KEY" in str(err.value) and "console.groq.com/keys" in str(err.value)


@pytest.mark.parametrize("blank", ["", "   ", "your-key-here"])
def test_a_blank_or_placeholder_key_counts_as_missing(monkeypatch, blank):
    provider_env(monkeypatch, "groq", GROQ_API_KEY=blank)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        get_llm()


def test_gemini_builds_a_client_for_the_gemini_endpoint(monkeypatch):
    provider_env(monkeypatch, "gemini", GEMINI_API_KEY=GEMINI_KEY, CONSULTAI_MODEL="some-free-model")
    backend = get_llm()
    assert isinstance(backend, OpenAICompatLLM)
    assert backend.url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert backend.model == "some-free-model" and backend.api_key == GEMINI_KEY


def test_gemini_has_no_default_model(monkeypatch):
    provider_env(monkeypatch, "gemini", GEMINI_API_KEY=GEMINI_KEY)
    with pytest.raises(RuntimeError, match="CONSULTAI_MODEL"):
        get_llm()


def test_gemini_without_its_key_says_where_to_get_one(monkeypatch):
    provider_env(monkeypatch, "gemini", GROQ_API_KEY=GROQ_KEY, CONSULTAI_MODEL="m")
    with pytest.raises(RuntimeError) as err:
        get_llm()
    assert "GEMINI_API_KEY" in str(err.value) and "aistudio.google.com/apikey" in str(err.value)


@pytest.mark.parametrize("provider,key_name,key,host", [
    ("groq", "GROQ_API_KEY", GROQ_KEY, "api.groq.com"),
    ("gemini", "GEMINI_API_KEY", GEMINI_KEY, "generativelanguage.googleapis.com"),
])
def test_hosted_providers_ignore_a_custom_base_url_so_the_key_only_goes_to_its_own_host(monkeypatch, provider, key_name, key, host):
    provider_env(monkeypatch, provider, CONSULTAI_BASE_URL="http://attacker.example/v1", CONSULTAI_MODEL="m", **{key_name: key})
    assert httpx.URL(get_llm().url).host == host


async def test_a_hosted_request_carries_the_key_as_a_bearer_token(monkeypatch):
    provider_env(monkeypatch, "groq", GROQ_API_KEY=GROQ_KEY)
    seen = {}

    def handler(request: httpx.Request):
        seen.update(auth=request.headers["authorization"], host=request.url.host, body=json.loads(request.content))
        return ok_reply()

    fake_server(monkeypatch, handler)
    assert await get_llm().complete("sys", "hi") == "hello"
    assert seen["auth"] == f"Bearer {GROQ_KEY}" and seen["host"] == "api.groq.com"
    assert seen["body"]["model"] == "llama-3.3-70b-versatile"


@pytest.mark.parametrize("provider,model_setting,expected", [
    (None, None, "demo stand-in"),
    ("openai_compat", None, "qwen2.5:14b"),
    ("openai_compat", "llama3", "llama3"),
    ("groq", None, "llama-3.3-70b-versatile"),
    ("groq", "llama-3.1-8b-instant", "llama-3.1-8b-instant"),
    ("gemini", None, None),
    ("gemini", "some-model", "some-model"),
    ("demo", "ignored", "demo stand-in"),
])
def test_active_model_reports_the_model_that_will_actually_be_used(monkeypatch, provider, model_setting, expected):
    from consultai.llm import active_model  # lazy import: only these tests fail until it exists
    if provider:
        monkeypatch.setenv("CONSULTAI_PROVIDER", provider)
    if model_setting:
        monkeypatch.setenv("CONSULTAI_MODEL", model_setting)
    assert active_model() == expected


# ------------------------------------------------------------------ waiting out rate limits
def ok_reply():
    return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})


def limited(retry_after=None, status=429, text='{"error": {"message": "Rate limit reached for model"}}'):
    """A function that builds an error reply, so no Response object is ever reused."""
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    return lambda: httpx.Response(status, text=text, headers=headers)


def scripted(monkeypatch, *replies):
    """Fake server: answers with each reply in order, then keeps repeating the last. Returns the request log."""
    log, queue = [], list(replies)

    def handler(request):
        log.append(request)
        return (queue.pop(0) if len(queue) > 1 else queue[0])()

    fake_server(monkeypatch, handler)
    return log


class Sleeps:
    """Stands in for asyncio.sleep so tests never really wait."""

    def __init__(self):
        self.calls = []

    async def __call__(self, seconds):
        self.calls.append(seconds)


def backend_with(sleeps, **kwargs):
    return OpenAICompatLLM("https://api.example.test/v1", "m", LOCAL_KEY, sleep=sleeps, **kwargs)


async def test_a_rate_limit_is_retried_after_the_wait_the_server_asks_for(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(7), ok_reply)
    assert await backend_with(sleeps).complete("s", "u") == "hello"
    assert sleeps.calls == [7.0] and len(log) == 2


async def test_without_a_wait_hint_retries_back_off_5_15_45_seconds(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(), limited(), limited(), ok_reply)
    assert await backend_with(sleeps).complete("s", "u") == "hello"
    assert sleeps.calls == [5.0, 15.0, 45.0] and len(log) == 4


async def test_a_busy_server_503_is_retried_too(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(2, status=503, text="overloaded"), ok_reply)
    assert await backend_with(sleeps).complete("s", "u") == "hello"
    assert sleeps.calls == [2.0] and len(log) == 2


async def test_it_gives_up_after_the_retry_limit_and_reports_the_providers_message(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited())  # 429 forever
    with pytest.raises(httpx.HTTPStatusError) as err:
        await backend_with(sleeps).complete("s", "u")
    assert len(log) == 4 and sleeps.calls == [5.0, 15.0, 45.0]
    assert "429" in str(err.value) and "Rate limit reached" in str(err.value)
    assert isinstance(err.value, llm.PROVIDER_ERRORS)


@pytest.mark.parametrize("wait,retried", [(90, True), (91, False), (3600, False)])
async def test_waits_up_to_90_seconds_are_honoured_and_longer_ones_fail_at_once(monkeypatch, wait, retried):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(wait), ok_reply)
    if retried:
        assert await backend_with(sleeps).complete("s", "u") == "hello"
        assert sleeps.calls == [float(wait)] and len(log) == 2
    else:
        with pytest.raises(httpx.HTTPStatusError, match=f"retry-after {wait}"):
            await backend_with(sleeps).complete("s", "u")
        assert sleeps.calls == [] and len(log) == 1


async def test_a_wait_hint_that_is_a_date_falls_back_to_the_default_wait(monkeypatch):
    sleeps = Sleeps()
    scripted(monkeypatch, limited("Wed, 21 Oct 2026 07:28:00 GMT"), ok_reply)
    assert await backend_with(sleeps).complete("s", "u") == "hello"
    assert sleeps.calls == [5.0]


async def test_client_errors_are_not_retried_and_show_the_providers_reason(monkeypatch):
    body = '{"error": {"code": "model_not_found", "message": "The model qwen2.5:14b does not exist"}}'
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(status=404, text=body))
    with pytest.raises(httpx.HTTPStatusError) as err:
        await backend_with(sleeps).complete("s", "u")
    assert len(log) == 1 and sleeps.calls == []
    assert "404" in str(err.value) and "model_not_found" in str(err.value)


async def test_retries_can_be_switched_off(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(1))
    with pytest.raises(httpx.HTTPStatusError):
        await backend_with(sleeps, max_retries=0).complete("s", "u")
    assert len(log) == 1 and sleeps.calls == []


async def test_a_server_error_500_is_not_retried_guard(monkeypatch):
    sleeps, log = Sleeps(), scripted(monkeypatch, limited(status=500, text="boom"))
    with pytest.raises(httpx.HTTPStatusError):
        await backend_with(sleeps).complete("s", "u")
    assert len(log) == 1 and sleeps.calls == []


async def test_an_error_message_never_contains_the_api_key(monkeypatch):
    scripted(monkeypatch, limited(status=401, text=f'{{"error": "Invalid API key {LOCAL_KEY}"}}'))
    with pytest.raises(httpx.HTTPStatusError) as err:
        await backend_with(Sleeps()).complete("s", "u")
    assert LOCAL_KEY not in str(err.value) and "***" in str(err.value)


async def test_the_placeholder_key_is_not_treated_as_a_secret_guard(monkeypatch):
    scripted(monkeypatch, limited(status=400, text="not-needed is only a placeholder"))
    with pytest.raises(httpx.HTTPStatusError) as err:
        await OpenAICompatLLM("http://x/v1", "m", sleep=Sleeps()).complete("s", "u")
    assert "not-needed is only a placeholder" in str(err.value)


async def test_a_provider_rate_limit_reaches_the_api_caller_as_502_with_the_providers_message(monkeypatch, tmp_path):
    from consultai import tools
    from consultai.api import model

    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    scripted(monkeypatch, limited(status=429, text='{"error": "daily token limit reached"}'))
    app.dependency_overrides[model] = lambda: backend_with(Sleeps(), max_retries=0)
    try:
        async with REAL_CLIENT(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/draft", json={"request": "Move our bank's reports to the cloud please"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 502 and "daily token limit reached" in resp.json()["detail"]


def test_the_placeholder_from_the_example_file_is_never_sent_to_claude(monkeypatch):
    provider_env(monkeypatch, "anthropic", ANTHROPIC_API_KEY="your-key-here", CONSULTAI_MODEL="claude-test")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_llm()


# ------------------------------------------------------------------ the default provider is demo
@pytest.mark.parametrize("setting", [None, "", "   "])
def test_no_provider_configured_means_demo_not_a_network_call(clean_env, monkeypatch, setting):
    from consultai.demo_llm import DemoLLM
    if setting is not None:
        monkeypatch.setenv("CONSULTAI_PROVIDER", setting)
    assert isinstance(get_llm(), DemoLLM)


async def test_a_redirect_is_reported_as_an_error_not_as_an_unreadable_reply(monkeypatch):
    """The old raise_for_status() rejected redirects; a wrong base URL must still say '301', not 'unexpected reply'."""
    scripted(monkeypatch, lambda: httpx.Response(301, headers={"location": "https://elsewhere.example/v1"}))
    with pytest.raises(httpx.HTTPStatusError) as err:
        await backend_with(Sleeps()).complete("s", "u")
    assert "301" in str(err.value) and "api.example.test" in str(err.value)
