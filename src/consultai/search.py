"""Store the pieces in Chroma and search them by meaning."""
from __future__ import annotations

from pathlib import Path

import chromadb

from consultai.ingest import DATA_DIR, load_chunks, parse_document

DB_DIR = Path(__file__).resolve().parents[2] / ".chroma"
COLLECTION = "case_studies"


def _collection(db_dir: Path | None = None):
    client = chromadb.PersistentClient(path=str(db_dir or DB_DIR))
    # cosine = compare by direction of the meaning-numbers, not their size
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _full_text(meta: dict, fallback: str) -> str:
    """The whole document, not just the matching piece (effort and team sit in other pieces)."""
    try:
        return parse_document(DATA_DIR / meta["file"])[1]
    except OSError:  # file removed since the index was built
        return fallback


def build_index(db_dir: Path | None = None) -> int:
    """(Re)build the search index from the documents. Returns the piece count."""
    client = chromadb.PersistentClient(path=str(db_dir or DB_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    chunks = load_chunks()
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
    col = _collection(db_dir)
    if col.count() == 0:  # fresh clone: no index yet, so build it once
        build_index(db_dir)
        col = _collection(db_dir)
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
