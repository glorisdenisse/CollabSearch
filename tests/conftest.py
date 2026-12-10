"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # make tests/fakes.py importable

from collabsearch.storage.query_db import QueryDatabase  # noqa: E402


@pytest.fixture
def tmp_query_db(tmp_path):
    """An initialized QueryDatabase in a temporary folder."""
    db = QueryDatabase(tmp_path / "data" / "cola_database.csv")
    db.initialize()
    return db
