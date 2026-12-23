"""MCP server: exposes the functions in consultai.tools to any MCP client.

Run it:   python -m consultai.mcp_server
It talks over stdin/stdout (the standard way a local MCP server is launched).
"""
from mcp.server.mcpserver import MCPServer

from consultai import tools

mcp = MCPServer("consultai")


@mcp.tool()
def search_case_studies(question: str, industry: str | None = None, k: int = 3) -> dict:
    """Find past projects, services and lessons that match a client request.

    Returns matches with a similarity score (0 to 1). If nothing is similar
    enough it returns no matches; do not invent a project in that case.
    industry (optional): banking, retail, telecom, insurance, healthcare,
    public_sector or manufacturing.
    """
    return tools.search_case_studies(question, industry, k)


@mcp.tool()
def get_rate_card() -> dict:
    """Get the daily rates per role, the discount and contingency rules, and the card's validity.

    status is current, expired or not_yet_valid. When it is not current the result has a
    warning, and any rates quoted must be described as indicative only.
    """
    return tools.get_rate_card()


@mcp.tool()
def save_draft(title: str, content: str) -> dict:
    """Save a finished proposal draft (markdown text) and return the file name."""
    return tools.save_draft(title, content)


if __name__ == "__main__":
    mcp.run()  # stdio
