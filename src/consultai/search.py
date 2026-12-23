"""Store the pieces in Chroma and search them by meaning."""
from __future__ import annotations

from pathlib import Path

import chromadb

from consultai import ingest

DB_DIR = Path(__file__).resolve().parents[2] / ".chroma"
COLLECTION = "case_studies"


def _fresh_collection(db_dir: Path | None = None):
    """Open the index, rebuilding it first if it is missing or the documents have changed."""
    client = chromadb.PersistentClient(path=str(db_dir or DB_DIR))
    try:
        col = client.get_collection(COLLECTION)
        if (col.metadata or {}).get("data_hash") == ingest.data_fingerprint() and col.count() > 0:
            return col
    except Exception:  # no index yet
        pass
    build_index(db_dir)
    return client.get_collection(COLLECTION)


def _full_text(meta: dict, fallback: str) -> str:
    """The whole document, not just the matching piece (effort and team sit in other pieces)."""
    try:
        return ingest.parse_document(ingest.DATA_DIR / meta["file"])[1]
    except OSError:  # file removed since the index was built
        return fallback


def build_index(db_dir: Path | None = None) -> int:
    """(Re)build the search index from the documents. Returns the piece count."""
    client = chromadb.PersistentClient(path=str(db_dir or DB_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    # cosine = compare by direction of the meaning-numbers, not their size
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "data_hash": ingest.data_fingerprint()})
    chunks = ingest.load_chunks()
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def search(
    query: str,
    k: int = 3,
    industry: str | None = None,
    include_deprecated: bool = False,
    db_dir: Path | None = None,
) -> list[dict]:
    """Find the k best documents for a question.

    Several pieces can come from one document, so we keep only the best piece
    per document. Deprecated services are hidden unless asked for.
    """
    col = _fresh_collection(db_dir)
    where: dict | None = None
    clauses = []
    if industry:
        clauses.append({"industry": industry})
    if not include_deprecated:
        clauses.append({"status": {"$ne": "deprecated"}})
    if len(clauses) == 1:
        where = clauses[0]
    elif clauses:
        where = {"$and": clauses}

    res = col.query(query_texts=[query], n_results=k * 4, where=where)
    seen: dict[str, dict] = {}
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if meta["doc_id"] in seen:
            continue
        seen[meta["doc_id"]] = {
            "doc_id": meta["doc_id"],
            "title": meta["title"],
            "type": meta["type"],
            "industry": meta["industry"],
            "year": meta["year"],
            "status": meta["status"],
            "outcome": meta["outcome"],
            "score": round(1 - dist, 3),  # higher = closer match
            "text": _full_text(meta, doc),
        }
    return list(seen.values())[:k]


if __name__ == "__main__":
    print(f"Indexed {build_index()} pieces.")
