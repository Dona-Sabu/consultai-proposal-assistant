"""Describe a finished run for display: verdict, source and review tables, and a step-by-step trace.

Pure functions with no Streamlit dependency, so they are tested directly.
"""
from __future__ import annotations

from consultai.agents import RULES

MODEL_REVIEW_LABEL = "Model review against the client requirements"
STEP_LABELS = {"analyst": "Analyst", "research": "Research", "writer": "Writer", "reviewer": "Reviewer", "finish": "Save"}


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def verdict(final: dict) -> tuple[str, str]:
    """(label, level) for a finished run; level is one of info, ok, warn."""
    if final.get("vague"):
        return "Needs clarification", "info"
    if final.get("approved"):
        return "Approved", "ok"
    return "Needs human review", "warn"


def sources_rows(matches: list[dict]) -> list[dict]:
    """One table row per matching document, without the full text."""
    return [{"ID": m["doc_id"], "Title": m["title"], "Type": (m.get("type") or "").replace("_", " "),
             "Status": m.get("status") or "n/a", "Outcome": m.get("outcome") or "n/a", "Score": m["score"]}
            for m in matches]


def review_rows(rule_issues: dict[str, list[str]], model_issues: list[str]) -> list[dict]:
    """One row per deterministic rule, then one row for the model's own review."""
    def row(label: str, issues: list[str]) -> dict:
        return {"Check": label, "Result": "Failed" if issues else "Passed", "Detail": "; ".join(issues)}

    return [row(label, rule_issues.get(key, [])) for key, label in RULES] + [row(MODEL_REVIEW_LABEL, model_issues)]


def describe_step(node: str, data: dict) -> str:
    """One line saying what a pipeline step did, from the update that step produced."""
    if node == "analyst":
        if data.get("vague"):
            return f"Request is too vague: {_n(len(data.get('questions') or []), 'clarifying question')}"
        industry = data.get("industry")
        found = _n(len(data.get("requirements") or []), "requirement")
        return f"Extracted {found}; industry: {industry}" if industry else f"Extracted {found}; industry not identified"
    if node == "research":
        matches, rates = data.get("matches") or [], data.get("rates") or {}
        if matches:
            best = max(matches, key=lambda m: m["score"])
            found = f"Found {_n(len(matches), 'matching document')} (best: {best['doc_id']}, score {best['score']:.2f})"
        else:
            found = "No similar past project found"
        card, status = rates.get("id", "rate card"), rates.get("status", "current")
        if status == "expired":
            note = f"rate card {card} expired on {rates.get('valid_until', 'its end date')}"
        elif status == "not_yet_valid":
            note = f"rate card {card} is not valid until {rates.get('valid_from', 'its start date')}"
        else:
            note = f"rate card {card} is current"
        return f"{found}; {note}"
    if node == "writer":
        words, attempt = _n(len((data.get("draft") or "").split()), "word"), data.get("drafts", 1)
        return f"Draft {attempt} written ({words})" if attempt <= 1 else f"Draft {attempt} written after review ({words})"
    if node == "reviewer":
        count = len(data.get("issues") or [])
        return "No issues found" if count == 0 else f"{_n(count, 'issue')} found"
    if node == "finish":
        outcome = "Approved" if data.get("approved") else "Needs human review"
        return f"{outcome}; saved as {data.get('saved_file', 'the drafts folder')}"
    return "Completed"


def trace_rows(steps: list[dict]) -> list[dict]:
    """Rows for the pipeline table from [{node, seconds, detail}]."""
    return [{"Step": STEP_LABELS.get(s["node"], s["node"].replace("_", " ").title()),
             "Time (s)": float(round(s["seconds"], 2)), "What happened": s["detail"]} for s in steps]
