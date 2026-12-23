"""Check that the search finds the right document for realistic questions."""
import pytest

from consultai.search import build_index, search


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    build_index(db_dir=path)
    return path


# (question, document that must be in the top 3)
CASES = [
    ("move our bank's monthly regulatory reports to the cloud", "cs-001"),
    ("expose an old core banking system through APIs", "cs-002"),
    ("predict how much stock each supermarket store needs", "cs-003"),
    ("combine billing data from several systems after a merger", "cs-005"),
    ("automatically read and sort insurance claims from emails", "cs-007"),
    ("migrate old life insurance policies from a mainframe", "cs-008"),
    ("reduce missed patient appointments", "cs-009"),
    ("put government services online for residents", "cs-010"),
    ("monitor factory machines for downtime", "cs-011"),
    ("what do we charge per day for an architect", "rc-2026"),
    ("what usually goes wrong with data in projects", "ll-001"),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_right_document_in_top_3(db, question, expected):
    ids = [r["doc_id"] for r in search(question, k=3, db_dir=db)]
    assert expected in ids, f"{expected} not in {ids}"


def test_deprecated_service_hidden_by_default(db):
    ids = [r["doc_id"] for r in search("build nightly batch ETL jobs", k=5, db_dir=db)]
    assert "svc-002" not in ids


def test_deprecated_service_visible_when_asked(db):
    ids = [r["doc_id"] for r in search("nightly batch ETL jobs", k=5, include_deprecated=True, db_dir=db)]
    assert "svc-002" in ids


def test_industry_filter(db):
    results = search("moving systems to a new platform", k=5, industry="banking", db_dir=db)
    assert results and all(r["industry"] == "banking" for r in results)


def test_one_result_per_document(db):
    ids = [r["doc_id"] for r in search("cloud migration", k=5, db_dir=db)]
    assert len(ids) == len(set(ids))


def test_builds_index_by_itself_when_empty(tmp_path):
    # A brand-new folder has no index; search must build it instead of returning nothing.
    ids = [r["doc_id"] for r in search("move bank reports to the cloud", k=3, db_dir=tmp_path)]
    assert ids and ids[0] == "cs-001"
