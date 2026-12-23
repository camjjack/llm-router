"""The package reports the version it was installed as."""

from __future__ import annotations

import tomllib
from pathlib import Path

import llm_router


def test_version_matches_pyproject():
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert llm_router.__version__ == expected
