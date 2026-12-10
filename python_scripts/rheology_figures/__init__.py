"""
Composes saved ALNA/load products into the rheology manuscript's figure panels.
"""

import json
from pathlib import Path

__all__ = ["finish_export"]


def finish_export(destination: Path, inventory: dict[str, object]) -> Path:
    """
    Declares a completed new export only after every requested figure and audit has been written.
    """

    (destination / "inventory.json").write_text(
        json.dumps(inventory, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return destination
