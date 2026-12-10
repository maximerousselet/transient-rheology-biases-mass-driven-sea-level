"""
Applies workspace prerequisite validation to explicit pytest invocations.
"""

import sys
from importlib import import_module
from pathlib import Path

from pytest import Session

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import_module("numerical_runtime").configure_numerical_threads()


def pytest_sessionstart(session: Session) -> None:
    """
    Loads the shared gate without adding pytest discovery defaults.
    """

    import_module("pytest_validation").pytest_sessionstart(session)
