"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def tmp_query_db(tmp_path):
    """A QueryDatabase in a temporary folder."""
    raise NotImplementedError
