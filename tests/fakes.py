"""A scripted stand-in for the model, so tests need no network, key or cost."""
import json

import httpx


class FakeLLM:
    def __init__(self, analyst, writer_drafts, reviewer_issues):
        self.analyst, self.writer_drafts, self.reviewer_issues = analyst, list(writer_drafts), list(reviewer_issues)
        self.calls = []

    async def complete(self, system, user):
        role = system.split()[0].split(":")[1].strip(".")
        self.calls.append(role)
        if role == "ANALYST":
            return json.dumps(self.analyst)
        if role == "WRITER":
            return self.writer_drafts.pop(0)
        return json.dumps({"issues": self.reviewer_issues.pop(0)})


class RoleLLM:
    """Replies per role with RAW strings, so tests can send malformed model output.

    A reply that is an Exception is raised instead of returned.
    """

    def __init__(self, analyst, writer="Like [cs-001]. Risk: delays [cs-001]. [rc-2026] contingency.",
                 reviewer='{"issues": []}'):
        self.replies = {"ANALYST": analyst, "WRITER": writer, "REVIEWER": reviewer}
        self.calls = []

    async def complete(self, system, user):
        role = system.split()[0].split(":")[1].strip(".")
        self.calls.append(role)
        reply = self.replies[role]
        if isinstance(reply, Exception):
            raise reply
        return reply


def mock_http(monkeypatch, handler):
    """Make every httpx.AsyncClient used by consultai.llm talk to `handler` instead of the network."""
    from consultai import llm

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
