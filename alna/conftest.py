"""
Tests configuration to handle optional inline arguments.
"""

import sys
from importlib import import_module
from pathlib import Path

from pytest import FixtureRequest, Parser, Session, fixture

from integration_cli import (
    INTEGRATION_OPTIONS,
    IntegrationOptions,
    add_integration_options,
    validate_integration_options,
)


def pytest_addoption(parser: Parser) -> None:
    """
    Registers the integration options with pytest.
    """

    add_integration_options(add_option=parser.addoption)


@fixture
def test_config(request: FixtureRequest) -> IntegrationOptions:
    """
    Returns the integration options for the current pytest run.
    """

    return validate_integration_options(
        options={name: request.config.getoption(name) for name in INTEGRATION_OPTIONS}
    )


def pytest_sessionstart(session: Session) -> None:
    """
    Delegates upstream validation to the parent workspace when available.
    """

    if (Path(__file__).resolve().parents[1] / "scripts" / "pytest_validation.py").is_file():

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import_module("pytest_validation").pytest_sessionstart(session)
