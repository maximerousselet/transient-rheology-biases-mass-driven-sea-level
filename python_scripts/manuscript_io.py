"""
Exports manuscript figures and reads verified saved load products.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.figure import Figure

from load_models.contracts import CompactRunResult
from load_models.figure_products import residual_trends
from load_models.manuscript_products import completed_product


def export_figure(figure: Figure, destination: Path) -> list[str]:
    """
    Writes a PNG/PDF pair and releases its figure.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    paths = []

    for extension in ("png", "pdf"):

        path = destination.with_suffix(f".{extension}")
        figure.savefig(path, dpi=150, bbox_inches="tight")
        paths.append(str(path))

    plt.close(figure)
    return paths


def saved_result(root: Path, task: str) -> tuple[CompactRunResult, Path]:
    """
    Verifies historical completion and payload bytes without requiring today's producer runtime.
    """

    result, attempt = completed_product(root, task)

    if not isinstance(result, CompactRunResult):

        raise ValueError("Figures require a compact schema 2 saved product.")

    return result, attempt


def residual_panels(
    models: dict[str, CompactRunResult], destination: Path
) -> list[tuple[str, xr.DataArray]]:
    """
    Builds four residual panels and preserves the recovered uniform trends and filter identities.
    """

    panels = []
    audit = {}

    for model, result in models.items():

        fields = residual_trends(result)
        audit[model] = fields.attrs
        panels.extend(
            (f"{model}: {label} residual", fields[name])
            for name, label in (
                ("raw", "Raw"),
                ("filtered", "DDK2"),
            )
        )

    (destination / "residual-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return panels
