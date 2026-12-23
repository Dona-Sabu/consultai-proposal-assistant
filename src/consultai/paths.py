"""Locate the project folders (data, search index, drafts, evaluation files).

Resolution order:
1. CONSULTAI_HOME, if set (used by the Docker image).
2. The source checkout, detected by a data/ folder two levels above this package.
3. The current working directory, for a regular (non-editable) install, where
   the package lives in site-packages and has no data/ folder next to it.
"""
from __future__ import annotations

import os
from pathlib import Path


def project_root(module_file: str | Path | None = None) -> Path:
    home = os.getenv("CONSULTAI_HOME")
    if home:
        return Path(home).resolve()
    checkout = Path(module_file or __file__).resolve().parents[2]
    if (checkout / "data").is_dir():
        return checkout
    return Path.cwd().resolve()


ROOT = project_root()
