"""Start the MCP server as a separate process and call it like any MCP client."""
import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


def server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "consultai.mcp_server"],
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
        cwd=str(ROOT),
    )


def payload(result) -> dict:
    """Get the dict a tool returned."""
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


@pytest.mark.asyncio
async def test_lists_three_tools():
    async with Client(server_params()) as client:
        tools = await client.list_tools()
        names = sorted(t.name for t in tools.tools)
        assert names == ["get_rate_card", "save_draft", "search_case_studies"]


@pytest.mark.asyncio
async def test_search_tool_finds_right_project():
    async with Client(server_params()) as client:
        result = await client.call_tool(
            "search_case_studies", {"question": "move bank reports to the cloud"}
        )
        data = payload(result)
        assert data["matches"][0]["doc_id"] == "cs-001"


@pytest.mark.asyncio
async def test_search_tool_says_nothing_found_for_unrelated_question():
    async with Client(server_params()) as client:
        result = await client.call_tool(
            "search_case_studies", {"question": "design a rocket engine for a satellite"}
        )
        data = payload(result)
        assert data["matches"] == []
        assert "Do not invent" in data["note"]


@pytest.mark.asyncio
async def test_rate_card_tool():
    async with Client(server_params()) as client:
        data = payload(await client.call_tool("get_rate_card", {}))
        assert data["rates"]["Solution architect"] == 1300
        assert any("contingency" in rule.lower() for rule in data["rules"])


@pytest.mark.asyncio
async def test_save_draft_writes_a_file_and_blocks_path_tricks(tmp_path, monkeypatch):
    # Call the function directly so the test does not write into the real drafts/ folder.
    from consultai import tools

    monkeypatch.setattr(tools, "DRAFTS_DIR", tmp_path)
    out = tools.save_draft("../../etc/evil title", "Some draft text")
    saved = list(tmp_path.iterdir())
    assert len(saved) == 1 and saved[0].parent == tmp_path
    assert ".." not in out["file"] and "/" not in out["file"]
    assert "Some draft text" in saved[0].read_text()


def test_save_draft_rejects_empty_content():
    from consultai import tools

    with pytest.raises(ValueError):
        tools.save_draft("A title", "   ")
