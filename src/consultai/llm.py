"""Model interface with swappable backends.

Pick the backend in .env with CONSULTAI_PROVIDER:
  openai_compat  any server that speaks the OpenAI chat format (Ollama, vLLM, ...)
  anthropic      the Claude API
  demo           fixed sample text from a stand-in model (no model needed; not real output)
"""
from __future__ import annotations

import json
import os
from typing import Protocol

import anthropic
import httpx
from dotenv import load_dotenv

load_dotenv()

# Errors that mean "the model could not be reached or refused us", from either backend.
PROVIDER_ERRORS = (httpx.HTTPError, anthropic.APIError)


class LLM(Protocol):
    async def complete(self, system: str, user: str) -> str: ...


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", timeout: float = 180):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.timeout = model, api_key, timeout

    async def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.post(self.url, json=body, headers={"Authorization": f"Bearer {self.api_key}"})
            resp.raise_for_status()
        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"] or ""  # null content = empty text
        except (ValueError, KeyError, IndexError, TypeError) as err:
            raise ValueError(f"unexpected reply from model server: {resp.text[:200]!r}") from err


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


def get_llm() -> LLM:
    provider = os.getenv("CONSULTAI_PROVIDER", "openai_compat")
    model = os.getenv("CONSULTAI_MODEL", "qwen2.5:14b")
    if provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("CONSULTAI_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
        return AnthropicLLM(model, key)
    if provider == "openai_compat":
        return OpenAICompatLLM(os.getenv("CONSULTAI_BASE_URL", "http://localhost:11434/v1"), model,
                               os.getenv("CONSULTAI_API_KEY", "not-needed"))
    if provider == "demo":
        from consultai.demo_llm import DemoLLM

        return DemoLLM()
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
