"""Read the synthetic documents and cut them into small searchable pieces."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from consultai.paths import ROOT

DATA_DIR = ROOT / "data" / "case_studies"
MAX_CHARS = 900  # a piece is at most about this long


def data_fingerprint(data_dir: Path | None = None) -> str:
    """A short code that changes whenever a document is added, removed or edited."""
    data_dir = data_dir or DATA_DIR
    digest = hashlib.sha256()
    for path in sorted(data_dir.glob("*.md")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def parse_document(path: Path) -> tuple[dict, str]:
    """Split a file into its header (between the --- lines) and its body text."""
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"{path.name}: missing --- header block")
    meta = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match.group(2).strip()


def split_body(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Cut text at blank lines, then join small paragraphs up to max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def load_chunks(data_dir: Path | None = None) -> list[dict]:
    """Return every piece with an id, the text to search and its source info."""
    data_dir = data_dir or DATA_DIR  # read at call time so tests can point at another folder
    chunks: list[dict] = []
    for path in sorted(data_dir.glob("*.md")):
        meta, body = parse_document(path)
        for i, piece in enumerate(split_body(body)):
            # Put the title in front so each piece still knows what it belongs to.
            text = f"{meta['title']}\n\n{piece}"
            chunks.append(
                {
                    "id": f"{meta['id']}#{i}",
                    "text": text,
                    "metadata": {
                        "doc_id": meta["id"],
                        "title": meta["title"],
                        "type": meta.get("type", ""),
                        "industry": meta.get("industry", ""),
                        "year": int(meta.get("year", 0)),
                        "status": meta.get("status", ""),
                        "outcome": meta.get("outcome", ""),
                        "file": path.name,
                    },
                }
            )
    return chunks
