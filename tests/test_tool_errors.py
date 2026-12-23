"""A failing MCP tool must be reported as a tool failure, not as a model problem."""
import httpx
import pytest

from consultai import tools
from consultai.agents import ToolError, call_tool, run
from consultai.api import app, model
from fakes import FakeLLM

REQ = "We want to move our bank's monthly regulatory reports to the cloud."
ANALYST = {"vague": False, "questions": [], "requirements": ["Move 40 reports"], "industry": "banking"}


@pytest.fixture
def unwritable_drafts(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file, so drafts/ cannot be created inside it")
    monkeypatch.setattr(tools, "DRAFTS_DIR", blocker / "drafts")


async def test_call_tool_raises_a_tool_error_naming_the_tool(unwritable_drafts):
    with pytest.raises(ToolError, match="save_draft"):
        await call_tool("save_draft", {"title": "t", "content": "body"})


async def test_the_run_stops_with_a_tool_error_not_a_json_error(unwritable_drafts):
    llm = FakeLLM(ANALYST, ["Like [cs-001]. [rc-2025] contingency. Risk: delays [cs-001]."], [[]])
    with pytest.raises(ToolError):
        await run(REQ, llm)


async def test_api_reports_a_tool_failure_as_500_with_the_tool_name(unwritable_drafts):
    llm = FakeLLM(ANALYST, ["Like [cs-001]. [rc-2025] contingency. Risk: delays [cs-001]."], [[]])
    app.dependency_overrides[model] = lambda: llm
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/draft", json={"request": REQ})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 500
    assert "save_draft" in resp.json()["detail"] and "unreadable" not in resp.json()["detail"]


async def test_tools_that_work_still_return_their_data_guard():
    data = await call_tool("get_rate_card", {})
    assert data["rates"]["Engagement lead"] == 1450
