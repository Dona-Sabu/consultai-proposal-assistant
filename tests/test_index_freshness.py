"""The search index is built from the documents. When the documents change, it must follow.

Tests marked (guard) pass on the current code and protect behaviour that must keep working.
"""
import shutil

import pytest

from consultai import ingest
from consultai import search as search_mod
from consultai.search import build_index, search

ROCKET = """---
id: {id}
title: Rocket engine design for a satellite launch
type: case_study
industry: aerospace
year: 2025
status: completed
outcome: success
---
# Rocket engine design for a satellite launch

We designed and test-fired a liquid-fuel rocket engine for a small satellite launch vehicle.
Thrust, fuel pumps and nozzle shape were tuned over 30 engine firings.
"""
QUESTION = "design a rocket engine for a satellite launch"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A private copy of the documents, so a test can change them freely."""
    folder = tmp_path / "case_studies"
    shutil.copytree(ingest.DATA_DIR, folder)
    monkeypatch.setattr(ingest, "DATA_DIR", folder)
    return folder


@pytest.fixture
def db(tmp_path, data):
    path = tmp_path / "chroma"
    build_index(path)
    return path


def ids(results):
    return [r["doc_id"] for r in results]


def test_a_new_document_is_found_without_a_manual_rebuild(data, db):
    assert "cs-012" not in ids(search(QUESTION, k=5, db_dir=db))
    (data / "cs-012-rocket.md").write_text(ROCKET.format(id="cs-012"), encoding="utf-8")
    assert ids(search(QUESTION, k=3, db_dir=db))[0] == "cs-012"


def test_a_removed_document_stops_being_returned(data, db):
    question = "monitor factory machines for downtime"
    assert ids(search(question, k=3, db_dir=db))[0] == "cs-011"
    next(data.glob("cs-011-*.md")).unlink()
    assert "cs-011" not in ids(search(question, k=5, db_dir=db))


def test_an_edited_document_is_searched_by_its_new_content(data, db):
    clinic = next(data.glob("cs-009-*.md"))
    clinic.write_text(ROCKET.format(id="cs-009"), encoding="utf-8")
    top = search(QUESTION, k=3, db_dir=db)[0]
    assert top["doc_id"] == "cs-009" and "rocket" in top["title"].lower()


def test_unchanged_documents_do_not_trigger_a_rebuild_guard(db, monkeypatch):
    rebuilds = []
    real = search_mod.build_index
    monkeypatch.setattr(search_mod, "build_index", lambda *a, **k: (rebuilds.append(1), real(*a, **k))[1])
    search("move bank reports to the cloud", k=3, db_dir=db)
    search("reduce missed appointments", k=3, db_dir=db)
    assert rebuilds == []


def test_asking_for_more_results_than_there_are_pieces_is_fine_guard(db):
    results = search("cloud migration", k=8, db_dir=db)
    assert 1 <= len(results) <= 8 and len(ids(results)) == len(set(ids(results)))


def test_text_falls_back_to_the_stored_piece_when_the_file_is_gone_guard(data):
    assert search_mod._full_text({"file": "does-not-exist.md"}, "stored piece") == "stored piece"
