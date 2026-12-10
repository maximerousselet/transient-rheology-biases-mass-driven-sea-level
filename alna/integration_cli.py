"""
Defines the integration options used by pytest and direct Python execution.
"""

from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from typing import Callable, TypedDict


class IntegrationOptions(TypedDict):
    """
    Defines the integration settings shared by pytest and direct execution.
    """

    account: str
    n_parameter_values: int
    n_periods: int


INTEGRATION_OPTIONS: dict[str, tuple[type[str] | type[int], str | int, str]] = {
    "account": (str, "grgs", "Run the integration in local mode if account=''."),
    "n_parameter_values": (
        int,
        2,
        "Number of parameter samples for integration tests.",
    ),
    "n_periods": (int, 2, "Number of periods to integrate the Love numbers at."),
}


def validate_integration_options(options: Mapping[str, object]) -> IntegrationOptions:
    """
    Validates dynamic parser values without coercing invalid integration settings.
    """

    account = options["account"]
    n_parameter_values = options["n_parameter_values"]
    n_periods = options["n_periods"]

    if not isinstance(account, str):

        raise TypeError("account must be a string.")

    if not isinstance(n_parameter_values, int) or isinstance(n_parameter_values, bool):

        raise TypeError("n_parameter_values must be an integer.")

    if not isinstance(n_periods, int) or isinstance(n_periods, bool):

        raise TypeError("n_periods must be an integer.")

    return {
        "account": account,
        "n_parameter_values": n_parameter_values,
        "n_periods": n_periods,
    }


def add_integration_options(add_option: Callable[..., object]) -> None:
    """
    Registers the integration options with the supplied parser method.
    """

    for name, (value_type, default, help_text) in INTEGRATION_OPTIONS.items():

        add_option(f"--{name}", type=value_type, default=default, help=help_text)


def parse_args() -> Namespace:
    """
    Parses the integration options for direct Python execution.
    """

    parser = ArgumentParser()
    add_integration_options(add_option=parser.add_argument)

    return parser.parse_args()
