"""
Workspace prerequisite validation for this library's tests.
"""

import sys
from importlib import import_module
from pathlib import Path

from pytest import Session


def pytest_sessionstart(session: Session) -> None:
    """
    Delegates upstream validation to the parent workspace when available.
    """

    if (Path(__file__).resolve().parents[1] / "scripts" / "pytest_validation.py").is_file():

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import_module("pytest_validation").pytest_sessionstart(session)
