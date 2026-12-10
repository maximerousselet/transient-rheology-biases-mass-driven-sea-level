"""
Reports attempts to request comparison panels excluded from this public source release.
"""

from pathlib import Path

__all__ = ["export_budgets", "export_main_result"]


def unavailable(*unused_arguments: object) -> Path:
    """
    Rejects unavailable comparison panels before reading data or writing figures.
    """

    raise ValueError("These comparison panels are available only in the private full collection.")


export_budgets = unavailable
export_main_result = unavailable
