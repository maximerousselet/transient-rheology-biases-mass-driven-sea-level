"""
Composes published temporal constraints and processed GRACE maps through current public APIs.
"""

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from load_models import compute_time_trend, load_grace_solution
from load_models.contracts import RunSpec
from load_models.histories import historical_scalar
from load_models.history_time import year_seconds
from load_models.history_uncertainty import ensemble_history_bounds
from load_models.inputs import bundled_ensemble, bundled_sources, read_history, verify_source
from load_models.manuscript_products import completed_product, require_native_task
from load_models.products import digest_file
from load_models.workflow_revisions import current_revision
from manuscript_io import export_figure
from scientific_figures.loading_constraints import (
    plot_extended_history,
    plot_loading_constraints,
    plot_processing_centres,
)

from . import finish_export


def export_centres(sources: list[str], destination: Path) -> Path:
    """
    Compares explicitly selected processed centre products on exactly matching native coordinates.
    """

    paths = dict(item.split("=", 1) for item in sources)

    if len(paths) != len(sources):

        raise ValueError("Centre source labels must be unique.")

    paths = {name: path for name, path in paths.items() if name.upper() != "UNIFORM"}

    trends = {
        name: compute_time_trend(
            load_grace_solution(Path(path), start="2003-01-01", end="2022-12-31"), "time"
        ).trend
        for name, path in paths.items()
    }
    destination.mkdir(parents=True, exist_ok=False)
    files = export_figure(plot_processing_centres(trends), destination / "figure_s1")
    return finish_export(
        destination,
        {
            "figure": "S1",
            "files": files,
            "sources": paths,
            "source_sha256": {name: digest_file(Path(path)) for name, path in paths.items()},
        },
    )


def extend_frederikse_history(history: xr.Dataset) -> xr.Dataset:
    """
    Adds annual regression-line samples through 2022, preserving each 2003–2018 OLS slope.
    """

    # Points on each original regression line preserve its OLS slope over 2003–2022.
    years = np.arange(2019, 2023)
    selected = history.history_mm.sel(year=slice(2003, 2018))
    coefficients = np.polyfit(selected.year.values - 2003, selected.values.T, 1)
    extension = xr.DataArray(
        coefficients[0, :, None] * (years - 2003) + coefficients[1, :, None],
        dims=("case", "year"),
        coords={"case": history.case, "year": years},
        attrs=history.history_mm.attrs,
    )
    return xr.concat([history.history_mm, extension], dim="year").to_dataset(name="history_mm")


def constraint_figure(number: str, spec: RunSpec, source: Path | None) -> Figure:
    """
    Derives either temporal constraint layout from its frozen scientific history policy.
    """

    policy = spec.settings.history
    sources = {item.role: item for item in bundled_sources()}

    if policy.history_method is None or policy.history_method == "conservative":

        raise ValueError("Manuscript history uncertainty requires a pinned ensemble method.")

    if number == "1":

        if source is None:

            raise ValueError("Figure 1 requires an explicitly selected native GRACE source.")

        with xr.open_dataset(bundled_ensemble().path) as ensemble:

            history = ensemble_history_bounds(ensemble, policy.history_method)

        history = extend_frederikse_history(history)
        trend = compute_time_trend(
            load_grace_solution(source, start="2003-01-01", end="2022-12-31"), "time"
        ).trend
        figure = plot_loading_constraints(history, trend)

    else:

        if policy.lia_start_year is None:

            raise ValueError("Figure S2 requires a pinned task with the LIA hypothesis enabled.")

        inputs = read_history(sources["frederikse_csv"], policy, sources.get("frederikse_ensemble"))
        years = np.linspace(policy.lia_start_year - 100, 2023, 3000)
        values, unused_slope = historical_scalar(spec, inputs, year_seconds(years))
        figure = plot_extended_history(
            xr.DataArray(
                values,
                dims="year",
                coords={"year": years},
                attrs={"units": "mm", "case": policy.history_case},
            )
        )

    return figure


def export_constraints(
    number: str, study: Path, task: str, source: Path | None, destination: Path
) -> Path:
    """
    Uses bundled historical inputs only when their hashes match the pinned historical recipe.
    """

    root = current_revision(study.resolve())
    require_native_task(root, task)
    result, unused_attempt = completed_product(root, task)
    spatial_source = next(
        (
            item
            for item in result.spec.scientific.inputs.sources
            if item.role == "original_observations"
        ),
        None,
    )

    if number == "1" and source is not None:

        if spatial_source is None or digest_file(source) != spatial_source.sha256:

            raise ValueError("Figure 1 requires the pinned reference's original GRACE product.")

    sources = {item.role: item for item in bundled_sources()}

    for pinned in result.spec.scientific.inputs.sources:

        if pinned.role in ("frederikse_csv", "frederikse_ensemble"):

            if pinned.sha256 != sources[pinned.role].sha256:

                raise ValueError("Pinned history differs from the bundled authoritative input.")

            verify_source(sources[pinned.role])

    policy = result.spec.scientific.settings.history

    if policy.history_method is None or policy.history_method == "conservative":

        raise ValueError("Manuscript history uncertainty requires a pinned ensemble method.")

    destination.mkdir(parents=True, exist_ok=False)

    figure = constraint_figure(number, result.spec.scientific, source)

    paths = export_figure(figure, destination / f"figure_{number.lower()}")
    return finish_export(
        destination,
        {
            "figure": number,
            "files": paths,
            "study": str(root),
            "task": task,
            "grace_source": str(source),
            "grace_source_sha256": (
                spatial_source.sha256 if number == "1" and spatial_source else None
            ),
            "history_method": policy.history_method,
        },
    )
