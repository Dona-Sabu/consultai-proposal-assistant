"""Data, index and drafts folders must be found in a source checkout, in a Docker image and when overridden."""
from consultai import evaluation, ingest, search, tools
from consultai.paths import project_root


def test_environment_variable_overrides_everything(monkeypatch, tmp_path):
    monkeypatch.setenv("CONSULTAI_HOME", str(tmp_path))
    assert project_root() == tmp_path.resolve()


def test_source_checkout_layout_is_detected(monkeypatch, tmp_path):
    monkeypatch.delenv("CONSULTAI_HOME", raising=False)
    (tmp_path / "data").mkdir()
    assert project_root(tmp_path / "src" / "consultai" / "paths.py") == tmp_path.resolve()


def test_installed_copy_falls_back_to_the_working_directory(monkeypatch, tmp_path):
    """A regular pip install puts the package in site-packages, far from data/."""
    monkeypatch.delenv("CONSULTAI_HOME", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    installed = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "consultai" / "paths.py"
    assert project_root(installed) == work.resolve()


def test_every_module_uses_the_shared_root():
    from consultai.paths import ROOT
    assert ingest.DATA_DIR == ROOT / "data" / "case_studies"
    assert search.DB_DIR == ROOT / ".chroma"
    assert tools.DRAFTS_DIR == ROOT / "drafts"
    assert evaluation.ROOT == ROOT
    assert evaluation.REQUESTS_FILE == ROOT / "eval" / "requests.json"
