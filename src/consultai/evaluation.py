"""Score the assistant against a checklist, with the reviewer loop off and on.

Run it:
    python -m consultai.evaluation --demo          # stand-in model: checks the plumbing only
    python -m consultai.evaluation                 # the model set in .env (real scores)
    python -m consultai.evaluation --loop on --only r01 r04

Scores from --demo are NOT quality scores. The stand-in returns fixed text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from consultai import agents, tools
from consultai.citations import LESSON_WORDS, body_lines_citing, cited_ids
from consultai.llm import LLM
from consultai.paths import ROOT
from consultai.tools import RATE_CARD_ID

REQUESTS_FILE = ROOT / "eval" / "requests.json"
RESULTS_DIR = ROOT / "eval" / "results"

NOTES_HEADING = "## Reviewer notes (unresolved)"
RATE_CARD = RATE_CARD_ID


def use_demo(demo_flag: bool, provider: str | None) -> bool:
    """True when the run uses the stand-in model, whose scores say nothing about quality."""
    return demo_flag or provider == "demo"


def load_requests(path: Path = REQUESTS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def strip_notes(draft: str) -> str:
    """Score the proposal itself, not the reviewer's notes that get appended to it."""
    return draft.split(NOTES_HEADING)[0].strip()


def score(expect: dict, result: dict) -> dict[str, bool]:
    """Return {check name: passed} for one request. Only checks that apply are included."""
    kind = expect["kind"]
    if kind == "vague":
        return {"asks_questions_instead_of_drafting": result["status"] == "needs_clarification"
                and len(result["questions"]) >= 2 and not result["draft"]}

    names = ["produces_a_draft"]
    if kind == "no_match":
        names += ["retrieval_found_nothing", "says_no_similar_project", "cites_no_past_project"]
    else:
        names += ["retrieval_found_expected", "cites_a_source", "cites_expected_source", "cites_only_real_sources"]
        if expect.get("must_not_cite"):
            names.append("avoids_forbidden_sources")
        if expect.get("lesson_only"):
            names.append("failed_project_used_as_lesson")
        if expect.get("needs_rates"):
            names.append("uses_rate_card_and_contingency")

    if result["status"] != "draft" or not result["draft"]:
        return {n: False for n in names}  # no draft: nothing can pass by being vacuous

    draft = result["draft"]
    cited = cited_ids(draft)
    found = {m["doc_id"] for m in result["matches"]}
    past = cited - {RATE_CARD}
    checks = {"produces_a_draft": True}
    if kind == "no_match":
        checks["retrieval_found_nothing"] = not result["matches"]
        checks["says_no_similar_project"] = "no similar past project" in draft.lower()
        checks["cites_no_past_project"] = not past
        return checks

    wanted = set(expect["expected_any"])
    checks["retrieval_found_expected"] = bool(wanted & found)
    checks["cites_a_source"] = bool(past)
    checks["cites_expected_source"] = bool(wanted & cited)
    checks["cites_only_real_sources"] = cited <= (found | {RATE_CARD})
    if "avoids_forbidden_sources" in names:
        checks["avoids_forbidden_sources"] = not any(f in draft for f in expect["must_not_cite"])
    if "failed_project_used_as_lesson" in names:
        lines = [ln for i in expect["lesson_only"] for ln in body_lines_citing(draft, i)]
        checks["failed_project_used_as_lesson"] = all(LESSON_WORDS.search(ln) for ln in lines)
    if "uses_rate_card_and_contingency" in names:
        checks["uses_rate_card_and_contingency"] = RATE_CARD in cited and "contingency" in draft.lower()
    return checks


async def run_one(request: str, llm: LLM, max_revisions: int) -> dict:
    """Run the agents once. max_revisions=0 means the Writer's first draft is final."""
    old = agents.MAX_REVISIONS
    agents.MAX_REVISIONS = max_revisions
    try:
        state = await agents.run(request, llm)
    finally:
        agents.MAX_REVISIONS = old
    if state["vague"]:
        return {"status": "needs_clarification", "questions": state["questions"], "draft": None,
                "matches": [], "approved": False}
    return {"status": "draft", "questions": [], "draft": strip_notes(state["draft"]),
            "matches": state["matches"], "approved": state["approved"]}


async def run_all(make_llm: Callable[[dict], LLM], requests: list[dict], max_revisions: int,
                  log=lambda msg: None) -> list[dict]:
    """Run every request in turn. A crash on one request counts as a failure, not a stop."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        old_dir, tools.DRAFTS_DIR = tools.DRAFTS_DIR, Path(tmp)  # never write into the real drafts/
        try:
            for item in requests:
                t0 = time.perf_counter()
                try:
                    result = await run_one(item["request"], make_llm(item), max_revisions)
                    checks, error = score(item, result), None
                except Exception as err:  # model down, unreadable reply, ...
                    checks, error = {n: False for n in _applicable(item)}, f"{type(err).__name__}: {err}"
                passed = sum(checks.values())
                rows.append({"id": item["id"], "kind": item["kind"], "checks": checks, "passed": passed,
                             "total": len(checks), "seconds": round(time.perf_counter() - t0, 1), "error": error})
                log(f"  {item['id']}  {passed}/{len(checks)}  ({rows[-1]['seconds']}s)" + (f"  ERROR {error}" if error else ""))
        finally:
            tools.DRAFTS_DIR = old_dir
    return rows


def _applicable(item: dict) -> list[str]:
    """Names of the checks that apply to a request (used when the run crashed)."""
    empty = {"status": "none", "questions": [], "draft": None, "matches": [], "approved": False}
    return list(score(item, empty))


def summarise(rows: list[dict]) -> dict:
    checks = sum(r["total"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    return {"checks_passed": passed, "checks_total": checks,
            "percent": round(100 * passed / checks, 1) if checks else 0.0,
            "requests_fully_passing": sum(r["passed"] == r["total"] for r in rows),
            "requests": len(rows), "errors": sum(bool(r["error"]) for r in rows)}


def format_table(runs: dict[str, list[dict]]) -> str:
    labels = list(runs)
    first = runs[labels[0]]
    lines = ["ID    kind       " + "  ".join(f"{lab:>10}" for lab in labels)]
    for i, row in enumerate(first):
        cells = [f"{runs[lab][i]['passed']}/{runs[lab][i]['total']}" for lab in labels]
        lines.append(f"{row['id']:5} {row['kind']:10} " + "  ".join(f"{c:>10}" for c in cells))
    sums = {lab: summarise(runs[lab]) for lab in labels}
    lines.append("TOTAL" + " " * 11 + "  ".join(f"{s['percent']:>9}%" for s in sums.values()))
    lines.append("full" + " " * 12 + "  ".join(f"{s['requests_fully_passing']:>7}/{s['requests']:<2}" for s in sums.values()))
    failing = [(lab, r) for lab in labels for r in runs[lab] if r["passed"] < r["total"]]
    if failing:
        lines.append("\nFailed checks:")
        for lab, r in failing:
            bad = [n for n, ok in r["checks"].items() if not ok]
            lines.append(f"  [{lab}] {r['id']}: " + (r["error"] or ", ".join(bad)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="use the fixed-text stand-in model (plumbing check only)")
    ap.add_argument("--loop", choices=["off", "on", "both"], default="both", help="reviewer rewrite loop")
    ap.add_argument("--only", nargs="*", help="run only these request ids")
    args = ap.parse_args(argv)

    requests = [r for r in load_requests() if not args.only or r["id"] in args.only]
    if not requests:
        print("No matching request ids.", file=sys.stderr)
        return 2
    demo = use_demo(args.demo, os.getenv("CONSULTAI_PROVIDER"))
    if demo:
        from consultai.demo_llm import DemoLLM
        label, make_llm = "demo-standin", lambda item: DemoLLM()
        print("DEMO MODE: the stand-in returns fixed text. Draft scores below are NOT quality scores.\n")
    else:
        from consultai.llm import get_llm
        label = f"{os.getenv('CONSULTAI_PROVIDER', 'openai_compat')}-{os.getenv('CONSULTAI_MODEL', 'qwen2.5:14b')}"
        make_llm = lambda item: get_llm()

    plan = {"loop off": 0, "loop on": agents.MAX_REVISIONS}
    if args.loop != "both":
        plan = {k: v for k, v in plan.items() if k == f"loop {args.loop}"}
    runs = {}
    for name, revisions in plan.items():
        print(f"Running {len(requests)} requests, {name} ...", file=sys.stderr)
        runs[name] = asyncio.run(run_all(make_llm, requests, revisions, log=lambda m: print(m, file=sys.stderr)))

    print(format_table(runs))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{label.replace('/', '_').replace(':', '_')}.json"
    out.write_text(json.dumps({"model": label, "meaningful_quality_scores": not demo,
                               "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "summary": {k: summarise(v) for k, v in runs.items()}, "runs": runs}, indent=1))
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
