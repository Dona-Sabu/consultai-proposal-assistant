"""Tool implementations: search, rate card and save. No MCP dependency; mcp_server.py exposes them."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from consultai.ingest import DATA_DIR, parse_document
from consultai.search import search

DRAFTS_DIR = Path(__file__).resolve().parents[2] / "drafts"
RATE_CARD_FILE = DATA_DIR / "ratecard-2025.md"
MIN_SCORE = 0.30  # below this a match is too weak to trust


def search_case_studies(question: str, industry: str | None = None, k: int = 3) -> dict:
    """Find past projects and services that match a client request."""
    if not question.strip():
        return {"matches": [], "note": "Empty question."}
    k = max(1, min(k, 8))
    results = search(question, k=k, industry=industry or None)
    strong = [r for r in results if r["score"] >= MIN_SCORE]
    if not strong:
        return {
            "matches": [],
            "note": "No similar past project found. Do not invent one.",
        }
    return {"matches": strong, "note": f"{len(strong)} match(es) at or above score {MIN_SCORE}."}


def get_rate_card() -> dict:
    """Return the daily rates and the pricing rules."""
    meta, body = parse_document(RATE_CARD_FILE)
    rates = {}
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 2 and re.fullmatch(r"[\d,]+", cells[1]):
            rates[cells[0]] = int(cells[1].replace(",", ""))
    rules = [ln.lstrip("- ").strip() for ln in body.splitlines() if ln.startswith("- ")]
    return {
        "currency": "USD",
        "unit": "per person-day",
        "year": int(meta["year"]),
        "rates": rates,
        "rules": rules,
        "note": "Synthetic figures for demonstration.",
    }


def save_draft(title: str, content: str) -> dict:
    """Save a proposal draft as a markdown file in the drafts folder."""
    if not title.strip() or not content.strip():
        raise ValueError("title and content must not be empty")
    # Keep only safe filename characters so a title can never escape the folder.
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "draft"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    DRAFTS_DIR.mkdir(exist_ok=True)
    path = DRAFTS_DIR / f"{stamp}-{slug}.md"
    path.write_text(f"# {title.strip()}\n\n{content.strip()}\n", encoding="utf-8")
    return {"saved": True, "file": path.name, "characters": len(content)}
