"""Find which past projects a draft cites, and how it talks about them.

Shared by the Reviewer (agents.py) and the scorer (evaluation.py), so the two
always agree on what counts as a citation.
"""
from __future__ import annotations

import re

# [cs-001], (cs-001), [cs-001, cs-005], (see cs-005) ... any id-shaped token counts.
ID = re.compile(r"\b((?:cs|svc|rc|ll)-\d+)\b", re.I)
# Words that show a failed or stopped project is being used as a lesson or risk.
LESSON_WORDS = re.compile(
    r"fail|stopp|lesson|risk|avoid|late|delay|partial|overran|over budget|did not|didn't", re.I
)
HEADING = re.compile(r"^\s*#{1,6}\s")
SOURCES_HEADING = re.compile(r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:sources?|references?)(?:\*\*)?\s*:?\s*$", re.I)


def cited_ids(text: str) -> set[str]:
    """Every project/service id mentioned in the text, lower-cased."""
    return {m.lower() for m in ID.findall(text)}


def body_lines_citing(draft: str, doc_id: str) -> list[str]:
    """Lines in the body of the draft that talk about doc_id.

    A Sources list is only a list of references, so it is skipped, and so is
    any line that holds nothing but citations.
    """
    in_sources, found = False, []
    for line in draft.splitlines():
        if SOURCES_HEADING.match(line):
            in_sources = True
            continue
        if HEADING.match(line):
            in_sources = False
        if in_sources or doc_id not in cited_ids(line):
            continue
        if re.search(r"[A-Za-z]", ID.sub("", line)):  # has real words, not just ids
            found.append(line)
    return found
