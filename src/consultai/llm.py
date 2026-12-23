"""Model interface with swappable backends.

Pick the backend in .env with CONSULTAI_PROVIDER:
  demo           fixed sample text from a stand-in model (no model needed; not real output)
  groq           Groq hosted models, free tier available (needs GROQ_API_KEY)
  gemini         Google Gemini API, free tier available (needs GEMINI_API_KEY and CONSULTAI_MODEL)
  openai_compat  any server that speaks the OpenAI chat format (Ollama, vLLM, ...)
  anthropic      the Claude API (needs ANTHROPIC_API_KEY and CONSULTAI_MODEL)

Groq and Gemini are reached through their OpenAI-compatible endpoints with httpx, so no
provider SDK is required. Their endpoint URLs are fixed in this module: CONSULTAI_BASE_URL is
ignored for them, so an API key is only ever sent to that provider's own host.
"""
from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from typing import Protocol

import anthropic
import httpx
from dotenv import load_dotenv

load_dotenv()

# Errors that mean "the model could not be reached or refused us", from either backend.
PROVIDER_ERRORS = (httpx.HTTPError, anthropic.APIError)

NO_SECRET = {"", "not-needed"}  # api_key values that are not secrets, so they are never redacted
EXAMPLE_KEY = "your-key-here"   # placeholder in .env.example; treated as "no key set"

RETRY_STATUSES = {429, 503}     # rate limited, or the provider is busy
RETRY_WAITS = (5.0, 15.0, 45.0) # seconds to wait between attempts when the server gives no usable hint
MAX_RETRY_WAIT = 90.0           # a longer wait requested by the server is reported instead of waited out

HOSTED = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "key_url": "https://aistudio.google.com/apikey",
    },
}
# None means there is no safe default: the model must be named in CONSULTAI_MODEL.
DEFAULT_MODELS: dict[str, str | None] = {
    "openai_compat": "qwen2.5:14b",
    "groq": "llama-3.3-70b-versatile",
    "gemini": None,
    "anthropic": None,
}


class LLM(Protocol):
    async def complete(self, system: str, user: str) -> str: ...


def _retry_after(resp: httpx.Response) -> float | None:
    """Seconds the server asks us to wait, or None when absent or not a number (it may be a date)."""
    try:
        value = float(resp.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


class OpenAICompatLLM:
    """Chat client for any OpenAI-compatible server. Waits out rate limits and busy responses."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", timeout: float = 180,
                 max_retries: int = len(RETRY_WAITS), sleep: Callable[[float], Awaitable[None]] | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.timeout = model, api_key, timeout
        self.max_retries = max_retries
        self._sleep = sleep or asyncio.sleep

    def _clean(self, text: str, limit: int = 300) -> str:
        """Provider text that is safe to show: one line, the API key removed, length capped."""
        text = " ".join(text.split())
        if self.api_key not in NO_SECRET:
            text = text.replace(self.api_key, "***")  # before truncating, so a key is never cut in half
        return text[:limit]

    def _status_error(self, resp: httpx.Response, note: str | None = None) -> httpx.HTTPStatusError:
        message = f"{resp.status_code} from {resp.request.url.host}: {self._clean(resp.text)}"
        return httpx.HTTPStatusError(message + (f" ({note})" if note else ""), request=resp.request, response=resp)

    async def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                resp = await http.post(self.url, json=body, headers=headers)
            if resp.is_success:
                break
            if resp.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                raise self._status_error(resp)
            hint = _retry_after(resp)
            if hint is not None and hint > MAX_RETRY_WAIT:
                raise self._status_error(resp, f"retry-after {hint:g} seconds is too long to wait")
            await self._sleep(hint if hint is not None else RETRY_WAITS[min(attempt, len(RETRY_WAITS) - 1)])
        try:
            return resp.json()["choices"][0]["message"]["content"] or ""  # null content = empty text
        except (ValueError, KeyError, IndexError, TypeError) as err:
            raise ValueError(f"unexpected reply from model server: {self._clean(resp.text, 200)!r}") from err


class AnthropicLLM:
    def __init__(self, model: str, api_key: str):
        from anthropic import AsyncAnthropic

        self.client, self.model = AsyncAnthropic(api_key=api_key), model

    async def complete(self, system: str, user: str) -> str:
        msg = await self.client.messages.create(
            model=self.model, max_tokens=2000, temperature=0.2, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


def provider_name() -> str:
    """The provider selected in the environment. Nothing set means demo, which makes no network call."""
    return (os.getenv("CONSULTAI_PROVIDER") or "demo").strip().lower() or "demo"


def active_model() -> str | None:
    """The model name that will be used, or None when the provider needs one and it is not set."""
    provider = provider_name()
    if provider == "demo":
        return "demo stand-in"
    return (os.getenv("CONSULTAI_MODEL") or "").strip() or DEFAULT_MODELS.get(provider)


def _secret(name: str) -> str | None:
    value = (os.getenv(name) or "").strip()
    return None if value in ("", EXAMPLE_KEY) else value


def get_llm() -> LLM:
    provider = provider_name()
    if provider == "demo":
        from consultai.demo_llm import DemoLLM

        return DemoLLM()
    if provider in HOSTED:
        spec = HOSTED[provider]
        key = _secret(spec["key_env"])
        if not key:
            raise RuntimeError(f"CONSULTAI_PROVIDER={provider} but {spec['key_env']} is not set. "
                               f"Get a key at {spec['key_url']}")
        model = active_model()
        if not model:
            raise RuntimeError(f"CONSULTAI_PROVIDER={provider} needs CONSULTAI_MODEL, a model ID your account can use")
        return OpenAICompatLLM(spec["base_url"], model, key)
    if provider == "anthropic":
        key = _secret("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("CONSULTAI_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
        model = active_model()
        if not model:
            raise RuntimeError("CONSULTAI_PROVIDER=anthropic needs CONSULTAI_MODEL, a Claude model ID")
        return AnthropicLLM(model, key)
    if provider == "openai_compat":
        return OpenAICompatLLM(os.getenv("CONSULTAI_BASE_URL", "http://localhost:11434/v1"), active_model(),
                               os.getenv("CONSULTAI_API_KEY", "not-needed"))
    raise RuntimeError(f"Unknown CONSULTAI_PROVIDER: {provider}")


def as_bool(value) -> bool:
    """Read a yes/no from model output. Models sometimes send the string "false"."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "y", "1"}
    return bool(value)


def as_list(value) -> list[str]:
    """Read a list of strings from model output that may be null, one string, or mixed types."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else [value]
    return [str(i).strip() for i in items if i is not None and str(i).strip()]


def _balanced_end(text: str, start: int) -> int | None:
    """Index of the } that closes the { at `start`, ignoring braces inside strings. None if never closed."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _drop_trailing_commas(text: str) -> str:
    """Remove a comma that sits right before } or ], but never touch text inside strings."""
    out, in_string, escaped = [], False, False
    for i, ch in enumerate(text):
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "," and text[i + 1 :].lstrip()[:1] in ("}", "]"):
            continue
        out.append(ch)
    return "".join(out)


def extract_json(text: str) -> dict:
    """Models wrap JSON in prose or code fences; return the first object that parses.

    Curly words in the prose ({like this}) are skipped. A reply cut off before its
    closing brace is an error, not a reason to return some inner fragment.
    """
    pos = text.find("{")
    while pos != -1:
        end = _balanced_end(text, pos)
        if end is None:
            break  # the object was never closed: truncated reply
        span = text[pos : end + 1]
        for candidate in (span, _drop_trailing_commas(span)):
            try:
                return json.loads(candidate)
            except ValueError:
                continue
        pos = text.find("{", end + 1)
    raise ValueError(f"no JSON object in model reply: {text[:120]!r}")
