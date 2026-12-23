"""Analyst -> Research -> Writer -> Reviewer (-> Writer once) -> Finish, wired with LangGraph."""
from __future__ import annotations

import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from mcp import Client

from consultai.citations import LESSON_WORDS, body_lines_citing, cited_ids
from consultai.llm import LLM, as_bool, as_list, extract_json
from consultai.mcp_server import mcp as mcp_server
from consultai.tools import RATE_CARD_ID

MAX_REVISIONS = 1
INDUSTRIES = {"banking", "retail", "telecom", "insurance", "healthcare", "public_sector", "manufacturing"}

ANALYST = """ROLE:ANALYST. You read a client request for a consulting proposal.
Reply with JSON only: {"vague": bool, "questions": [str], "requirements": [str], "industry": str|null}.
vague=true when the request does not say what the client wants done (then give 2-4 questions).
Otherwise list 3-6 concrete requirements. industry is one of: banking, retail, telecom, insurance, healthcare, public_sector, manufacturing, or null."""

WRITER = """ROLE:WRITER. You write a proposal draft in markdown for a consultant.
Rules: use ONLY the matches and rates given. Cite every claim about past work as [id], e.g. [cs-001].
Never invent projects, numbers or ids. Never present a failed or stopped project as a success;
mention it only as a lesson or risk. Never propose a deprecated service.
If there are no matches, say "No similar past project found" and keep the draft short.
If the rate card has a warning (expired or not yet valid), say so next to the rates and describe them as indicative only.
Sections: Understanding, Proposed approach, Team and effort (use the rate card; add contingency), Risks, Sources."""

REVIEWER = """ROLE:REVIEWER. Check a proposal draft against the client requirements.
Reply with JSON only: {"issues": [str]}. List a requirement that the draft does not address, or a claim
that looks unsupported. Return {"issues": []} if the draft is fine."""


class State(TypedDict, total=False):
    request: str
    vague: bool
    questions: list[str]
    requirements: list[str]
    industry: str | None
    matches: list[dict]
    rates: dict
    draft: str
    issues: list[str]
    drafts: int
    approved: bool
    saved_file: str


class ToolError(RuntimeError):
    """An MCP tool failed. This is a server-side fault, not a problem with the model's reply."""


async def call_tool(name: str, args: dict) -> dict:
    """Call one of our MCP tools (the server runs in-process, same protocol as stdio)."""
    async with Client(mcp_server) as client:
        result = await client.call_tool(name, args)
    if getattr(result, "is_error", False):
        detail = result.content[0].text if result.content else "no details"
        raise ToolError(f"MCP tool '{name}' failed: {detail}")
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


QUOTES_RATES = re.compile(r"\$\s?\d|\b\d[\d,]{2,}\s*(?:usd\b|/\s*day|per\s+(?:person-)?day)", re.I)
VALIDITY_NOTICE = {
    "expired": re.compile(r"expired|no longer valid|out of date|outdated", re.I),
    "not_yet_valid": re.compile(r"not (?:yet )?valid|not yet in effect|not valid until", re.I),
}


def rate_card_issue(draft: str, rate_card: dict | None) -> str | None:
    """A draft that quotes rates from a card that is not valid today must say so."""
    status = (rate_card or {}).get("status", "current")
    if status == "current" or status not in VALIDITY_NOTICE:
        return None
    if RATE_CARD_ID not in cited_ids(draft) and not QUOTES_RATES.search(draft):
        return None  # no rates quoted, so there is nothing to caveat
    if VALIDITY_NOTICE[status].search(draft):
        return None
    if status == "expired":
        when = f"expired on {rate_card.get('valid_until', 'its end date')}"
    else:
        when = f"is not valid until {rate_card.get('valid_from', 'its start date')}"
    return (f"The rate card [{rate_card.get('id', RATE_CARD_ID)}] {when}, but the draft quotes its rates without saying so. "
            "State that the rates are out of date or not yet valid, and indicative only.")


def check_draft(draft: str, matches: list[dict], rate_card: dict | None = None) -> list[str]:
    """Deterministic rule checks that do not depend on model output quality."""
    issues: list[str] = []
    if (rate_issue := rate_card_issue(draft, rate_card)):
        issues.append(rate_issue)
    by_id = {m["doc_id"]: m for m in matches}
    cited = cited_ids(draft)
    if not matches:
        if "no similar" not in draft.lower():
            issues.append("No past project matched, but the draft does not say 'No similar past project found'.")
        if cited:
            issues.append(f"Draft cites {sorted(set(cited))} although no past project matched.")
        return issues
    if not cited:
        issues.append("The draft cites no sources. Cite past projects as [id].")
    for doc_id in sorted(set(cited)):
        if doc_id not in by_id and doc_id != RATE_CARD_ID:
            issues.append(f"[{doc_id}] was not in the search results. Do not invent sources.")
    for doc_id, m in by_id.items():
        if m["status"] == "deprecated" and doc_id in cited:
            issues.append(f"[{doc_id}] is a deprecated service and must not be proposed.")
        if m["outcome"] == "failed" or m["status"] == "stopped":
            if any(not LESSON_WORDS.search(line) for line in body_lines_citing(draft, doc_id)):
                issues.append(f"[{doc_id}] is a failed project but is cited without saying so. Use it as a lesson or risk.")
    return issues


def _projects_for_prompt(matches: list[dict]) -> str:
    """Show the Writer every match in full, so effort, team and risks are not cut off."""
    if not matches:
        return "(none: no similar past project was found)"
    return "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (status: {m['status'] or 'n/a'}, outcome: {m['outcome'] or 'n/a'})\n{m['text']}"
        for m in matches
    )


def build_graph(llm: LLM, tools=call_tool):
    async def analyst(state: State) -> State:
        out = extract_json(await llm.complete(ANALYST, state["request"]))
        raw = out.get("industry")
        industry = raw.strip().lower() if isinstance(raw, str) and raw.strip().lower() in INDUSTRIES else None
        return {"vague": as_bool(out.get("vague")), "questions": as_list(out.get("questions")),
                "requirements": as_list(out.get("requirements")), "industry": industry, "drafts": 0}

    async def research(state: State) -> State:
        found = await tools("search_case_studies", {"question": state["request"], "industry": state.get("industry")})
        if not found["matches"] and state.get("industry"):  # retry without the industry filter
            found = await tools("search_case_studies", {"question": state["request"]})
        return {"matches": found["matches"], "rates": await tools("get_rate_card", {})}

    async def writer(state: State) -> State:
        prompt = (f"CLIENT REQUEST:\n{state['request']}\n\nREQUIREMENTS:\n- " + "\n- ".join(state["requirements"])
                  + f"\n\nPAST PROJECTS (full text):\n{_projects_for_prompt(state['matches'])}"
                  + f"\n\nRATE CARD (json):\n{json.dumps(state['rates'], indent=1)}")
        if state.get("issues"):
            prompt += f"\n\nPREVIOUS DRAFT:\n{state['draft']}\n\nFIX THESE ISSUES:\n- " + "\n- ".join(state["issues"])
        draft = (await llm.complete(WRITER, prompt)).strip()
        return {"draft": draft, "drafts": state["drafts"] + 1}

    async def reviewer(state: State) -> State:
        issues = check_draft(state["draft"], state["matches"], state.get("rates"))
        prompt = "REQUIREMENTS:\n- " + "\n- ".join(state["requirements"]) + f"\n\nDRAFT:\n{state['draft']}"
        reply = await llm.complete(REVIEWER, prompt)  # a failing model call must surface, not be swallowed
        try:
            issues += as_list(extract_json(reply).get("issues"))
        except ValueError:
            pass  # reply without JSON (for example "Looks good!"): the rule checks above still apply
        return {"issues": issues}

    async def finish(state: State) -> State:
        draft, approved = state["draft"], not state["issues"]
        if not approved:  # never hide problems: attach the reviewer's notes
            draft += "\n\n## Reviewer notes (unresolved)\n" + "\n".join(f"- {i}" for i in state["issues"])
        title = "Proposal draft: " + state["request"].strip().splitlines()[0][:60]
        saved = await tools("save_draft", {"title": title, "content": draft})
        return {"draft": draft, "approved": approved, "saved_file": saved["file"]}

    def after_analyst(state: State) -> str:
        return "stop" if state["vague"] else "research"

    def after_review(state: State) -> str:
        # drafts counts the Writer's attempts: 1 = first draft. Allow MAX_REVISIONS rewrites.
        return "revise" if state["issues"] and state["drafts"] <= MAX_REVISIONS else "finish"

    g = StateGraph(State)
    for name, fn in [("analyst", analyst), ("research", research), ("writer", writer),
                     ("reviewer", reviewer), ("finish", finish)]:
        g.add_node(name, fn)
    g.add_edge(START, "analyst")
    g.add_conditional_edges("analyst", after_analyst, {"stop": END, "research": "research"})
    g.add_edge("research", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", after_review, {"revise": "writer", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()


async def run(request: str, llm: LLM) -> State:
    return await build_graph(llm).ainvoke({"request": request})


async def stream(request: str, llm: LLM):
    """Yield (step_name, state_update) as each agent finishes, for live progress."""
    async for update in build_graph(llm).astream({"request": request}, stream_mode="updates"):
        for node, data in update.items():
            yield node, data
