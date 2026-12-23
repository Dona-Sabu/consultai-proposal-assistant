"""Call the REST endpoint for real (in-process) with a scripted fake model."""
import httpx
import pytest

from consultai import tools
from consultai.api import app, model
from fakes import FakeLLM

ANALYST = {"vague": False, "questions": [], "requirements": ["Move 40 reports"], "industry": "banking"}
GOOD = "## Understanding\nLike [cs-001]. Risk: approvals took 5 extra weeks [cs-001].\n[rc-2025]"
REQ = {"request": "We want to move our bank's monthly regulatory reports to the cloud."}


@pytest.fixture(autouse=True)
def tmp_drafts(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)


def client_with(llm):
    app.dependency_overrides[model] = lambda: llm
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture(autouse=True)
def reset_overrides():
    yield
    app.dependency_overrides.clear()


async def test_health():
    async with client_with(None) as c:
        assert (await c.get("/health")).json() == {"ok": True}


async def test_draft_approved_with_sources():
    async with client_with(FakeLLM(ANALYST, [GOOD], [[]])) as c:
        r = await c.post("/draft", json=REQ)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "approved"
    assert body["sources"][0]["doc_id"] == "cs-001" and body["saved_file"].endswith(".md")
    assert body["issues"] == [] and body["seconds"] >= 0


async def test_vague_request_returns_questions_not_a_draft():
    vague = {"vague": True, "questions": ["Which systems?"], "requirements": [], "industry": None}
    async with client_with(FakeLLM(vague, [], [])) as c:
        body = (await c.post("/draft", json={"request": "make us digital please"})).json()
    assert body["status"] == "needs_clarification" and body["questions"] == ["Which systems?"] and body["draft"] is None


async def test_unresolved_issues_are_reported():
    bad = "We will move the reports."
    async with client_with(FakeLLM(ANALYST, [bad, bad], [["Missing risks"], ["Missing risks"]])) as c:
        body = (await c.post("/draft", json=REQ)).json()
    assert body["status"] == "needs_review" and "Missing risks" in body["issues"]


@pytest.mark.parametrize("payload", [{}, {"request": "short"}, {"request": "x" * 5000}])
async def test_bad_input_is_rejected(payload):
    async with client_with(FakeLLM(ANALYST, [], [])) as c:
        assert (await c.post("/draft", json=payload)).status_code == 422


async def test_model_down_gives_502_not_a_crash():
    class Down:
        async def complete(self, system, user):
            raise httpx.ConnectError("connection refused")

    async with client_with(Down()) as c:
        r = await c.post("/draft", json=REQ)
    assert r.status_code == 502 and "Could not reach the model" in r.json()["detail"]


async def test_unreadable_model_reply_gives_502():
    class Garbage:
        async def complete(self, system, user):
            return "I think the answer is: yes."

    async with client_with(Garbage()) as c:
        r = await c.post("/draft", json=REQ)
    assert r.status_code == 502 and "unreadable" in r.json()["detail"]
