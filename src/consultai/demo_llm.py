"""A stand-in model for trying the screen with no model installed.

It does NOT write real proposals. It returns a fixed, clearly labelled sample
so you can see how the screen, the agents and the reviewer steps behave.
"""
from __future__ import annotations

import json
import re

VAGUE_WORDS = ("digital", "transform", "modernise", "modernize", "improve")


class DemoLLM:
    async def complete(self, system: str, user: str) -> str:
        role = system.split()[0].split(":")[1].strip(".")
        if role == "ANALYST":
            words = user.lower().split()
            vague = len(words) < 8 and any(w.startswith(VAGUE_WORDS) for w in words)
            industry = next((i for i in ("bank", "retail", "telecom", "insurance", "health") if i in user.lower()), None)
            industry = {"bank": "banking", "health": "healthcare"}.get(industry, industry)
            return json.dumps({
                "vague": vague,
                "questions": ["Which systems or processes are in scope?", "What is the deadline and budget range?",
                              "Who owns this on the client side?"] if vague else [],
                "requirements": [] if vague else ["Understand the client's current setup", "Move the workload safely",
                                                  "Keep data secure and in the right region"],
                "industry": industry,
            })
        if role == "WRITER":
            found = re.search(r"^\[([a-z]+-\d+)\] .*\(status:", user, re.M)
            first = found.group(1) if found else None
            if not first:
                return "No similar past project found. A discovery phase is recommended before any estimate."
            return (f"> **DEMO MODE: fixed sample text, not written by a real model.**\n\n"
                    f"## Understanding\nThe request resembles past work [{first}].\n\n"
                    f"## Proposed approach\nAssess, design, migrate in waves, run in parallel [{first}].\n\n"
                    f"## Team and effort\nRates from the 2025 rate card [rc-2025], plus 15% contingency.\n\n"
                    f"## Risks\nApprovals and data quality can delay the plan [{first}].\n\n"
                    f"## Sources\n[{first}] [rc-2025]")
        return json.dumps({"issues": []})
