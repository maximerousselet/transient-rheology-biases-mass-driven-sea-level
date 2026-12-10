"""
Exercises cached four-centre GRACE processing and exports EWH and linear trends.
"""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TextIO
from unittest.mock import patch

import numpy as np
import pyshtools
import xarray as xr
from tqdm.auto import tqdm

from grace_product_layout import default_data_root, register_completed_run
from pyGFOToolbox import GRACECollectionGrid, GRACECollectionSH, grace_grid2mean
from pyGFOToolbox.config import data_dir, input_cache_dir, mission_dir, source_input_dir
from pyGFOToolbox.correction import replace_low_degrees
from pyGFOToolbox.correction.gia_harmonics import correct_harmonic_gia, read_gia_harmonics
from pyGFOToolbox.processing.filter import (
    apply_ddk_filter,
    apply_le_filter,
    apply_mssa_filter,
    filter_by_unused_dates,
)
from pyGFOToolbox.processing.interp import interp_mssa

# MSSA restart: optional storage; changed blocks are recorded in MSSA_RESTART.md.
from pyGFOToolbox.processing.mssa_checkpoint import checkpoint_root, checkpoint_stage
from pyGFOToolbox.resources import verify_resources
from pyGFOToolbox.sh import geopotential_sh2ewh_sh
from pyGFOToolbox.utils import date_datetime2decimal_year

CENTRES = {
    "CSR": ("RL06", "RL06.3"),
    "GFZ": ("RL06", "RL06.3"),
    "JPL": ("RL06", "RL06.3"),
    "ITSG": ("Grace2018", "Grace_operational"),
}


def cached_download(
    solution_config: dict[str, str],
    out_dir: str,
    strict_check: bool = False,
    verbose: bool = False,
) -> None:
    """
    Requires existing snapshots instead of refreshing or downloading scientific inputs.
    """

    del strict_check, verbose
    filename = Path(solution_config["url"]).name

    if not (Path(out_dir) / filename).is_file():

        raise FileNotFoundError(f"Missing cached scientific input: {filename}.")


def synthesize(collection: GRACECollectionSH, interval: float) -> GRACECollectionGrid:
    """
    Synthesizes every available degree on cell centres, retaining EWH in centimetres.
    """

    ewh = geopotential_sh2ewh_sh(collection.data)
    latitude = np.arange(90 - interval / 2, -90, -interval)
    longitude = np.arange(-180 + interval / 2, 180, interval)
    grids = []

    for _, monthly in tqdm(
        ewh.groupby(level="date", sort=True),
        total=len(collection.date),
        desc=f"Synthesizing {collection.name} ({interval:g} degree)",
    ):

        degree = monthly.index.get_level_values("degree").to_numpy(dtype=int)
        order = monthly.index.get_level_values("order").to_numpy(dtype=int)
        coefficients = np.zeros((2, int(degree.max()) + 1, int(degree.max()) + 1))
        coefficients[0, degree, order] = monthly.C.to_numpy()
        coefficients[1, degree, order] = monthly.S.to_numpy()
        grids.append(
            pyshtools.expand.MakeGrid2D(
                coefficients,
                interval=interval,
                north=latitude[0],
                south=latitude[-1],
                west=longitude[0],
                east=longitude[-1],
            )
        )

    grid = GRACECollectionGrid()
    grid.name = collection.name
    grid.missions = collection.missions.copy()
    grid.centers = collection.centers.copy()
    grid.releases = collection.releases.copy()
    grid.type = collection.type
    grid.format = "Grid"
    grid.unit = "Equivalent Water Height [cm]"
    grid.processing = collection.processing + ["EWH synthesis, all input degrees, pyshtools"]
    grid.data = xr.DataArray(
        np.stack(grids),
        dims=("date", "lat", "lon"),
        coords={"date": collection.date, "lat": latitude, "lon": longitude},
        name="EWH",
    )
    grid.update()
    return grid


def export_grid(collection: GRACECollectionGrid, destination: Path) -> None:
    """
    Writes reloadable millimetre anomalies, an OLS trend, and interpolation flags.
    """

    field = (collection.data * 10).rename({"date": "time"}).rename("ewh")
    dates = collection.data.date.values
    years = np.array([date_datetime2decimal_year(date) for date in dates])
    years -= years.mean()
    values = np.asarray(field.values)

    if not np.isfinite(values).all() or len(years) < 2:

        raise ValueError("Export requires at least two epochs and finite EWH everywhere.")

    trend = np.einsum("t,tij->ij", years, values) / np.dot(years, years)
    field = field.assign_coords(time=np.array(dates, dtype="datetime64[ns]"))
    field.attrs = {"units": "mm", "long_name": "Equivalent water height anomaly"}
    dataset = field.to_dataset()
    dataset["trend"] = (("lat", "lon"), trend, {"units": "mm yr-1"})
    dataset["interpolated"] = (
        "time",
        np.array([date in collection.interpolated_date for date in dates], dtype=np.int8),
    )
    dataset.attrs = {
        "processing": json.dumps(collection.processing),
        "releases": ", ".join(collection.releases),
        "trend_model": "OLS intercept + linear time; no seasonal terms",
        "baseline": "temporal mean of exported epochs",
        "gia_correction": (
            "PELTIER, unsmoothed harmonics, before filtering"
            if "Corrected for GIA" in json.dumps(collection.processing)
            else "not applied"
        ),
        "processing_revision": "gia-before-filtering-v2",
    }
    dataset.to_netcdf(destination, engine="scipy")

    with xr.open_dataset(destination, engine="scipy") as reloaded:

        np.testing.assert_array_equal(reloaded.ewh.values, values)
        np.testing.assert_array_equal(reloaded.trend.values, trend)

    print(f"Exported {destination.name}: {dict(dataset.sizes)}", flush=True)


def load_centre(centre: str, data_root: Path = Path(data_dir)) -> GRACECollectionSH:
    """
    Loads the two local releases and rejects duplicated epochs or nonfinite coefficients.
    """

    releases = CENTRES[centre]
    collection = GRACECollectionSH(str(data_root / "GSM" / releases[0] / centre))
    collection.merge(GRACECollectionSH(str(data_root / "GSM" / releases[1] / centre)))
    collection.name = centre

    if collection.data.index.has_duplicates or not np.isfinite(collection.data.values).all():

        raise ValueError(f"Duplicate or nonfinite coefficients for {centre}.")

    return collection


# MSSA restart: named stage operation avoids capturing a changing loop variable.
def prepare_grid(collection: GRACECollectionSH, interval: float) -> GRACECollectionGrid:
    """
    Synthesizes one DDK7 and LE filtered centre.
    """

    ddk7 = apply_ddk_filter(collection, ddk_filter_level=7)
    le = apply_le_filter(ddk7, le_ddk_filter_level=7)
    return synthesize(le, interval)


# MSSA restart: existing preparation is extracted unchanged for stage storage.
def prepare_collections(arguments: argparse.Namespace) -> tuple[list[GRACECollectionSH], dict]:
    """
    Prepares the corrected harmonic inputs for all centres.
    """

    collections = []
    coverage = {}

    for centre in CENTRES:

        collection = load_centre(centre, arguments.data_root)
        coverage[centre] = {
            "raw_epochs": len(collection.date),
            "first": str(min(collection.date)),
            "last": str(max(collection.date)),
            "degree": collection.lmax,
        }

        if arguments.end_date is not None:

            collection.data = collection.data.loc[
                [
                    date
                    for date in collection.date
                    if dt.date(date.year, date.month, date.day) <= arguments.end_date
                ]
            ]

            if collection.data.empty:

                raise ValueError(f"No monthly epochs through {arguments.end_date} for {centre}.")

            collection.update()

        coverage[centre]["selected_epochs"] = len(collection.date)
        coverage[centre]["selected_last"] = str(max(collection.date))
        collection = filter_by_unused_dates(collection, max_unused_days=15)
        retained_dates = collection.date.copy()
        collection = replace_low_degrees(collection)

        if collection.date != retained_dates:

            raise ValueError(f"Cached low-degree corrections truncated {centre}'s record.")

        if arguments.months is not None:

            collection.data = collection.data.loc[collection.date[: arguments.months]]
            collection.update()

        if not arguments.without_gia:

            collection = correct_harmonic_gia(collection, read_gia_harmonics(collection.lmax))

        collection.remove_mean()
        collections.append(collection)
        coverage[centre]["corrected_epochs"] = len(collection.date)
        print(f"{centre}: {coverage[centre]}", flush=True)

    return collections, coverage


def run_pipeline(arguments: argparse.Namespace, output: Path) -> None:
    """
    Runs the selected four-centre branch with harmonic GIA subtraction before filtering.
    """

    verify_resources(Path(source_input_dir))
    # MSSA restart: retain corrected harmonic inputs and coverage together.
    collections, coverage = checkpoint_stage("prepared", lambda: prepare_collections(arguments))
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    le_grids = []

    for collection in tqdm(collections, desc="Processing centres"):

        if arguments.pipeline in {"ddk5", "both"}:

            ddk5 = apply_ddk_filter(collection, ddk_filter_level=5)
            grid = synthesize(ddk5, arguments.interval)
            grid.remove_mean()
            export_grid(grid, output / f"{collection.name}_DDK5.nc")

        if arguments.pipeline in {"mssa", "both"}:

            # MSSA restart: save each synthesized centre before long MSSA loops.
            le_grids.append(
                checkpoint_stage(
                    f"grid_{collection.name}",
                    partial(prepare_grid, collection, arguments.interval),
                )
            )

    if arguments.pipeline == "ddk5":

        return

    _, _, interpolated = interp_mssa(le_grids, window_size=None, n_components=8, n_sigma=3)

    for grid in interpolated:

        grid.remove_mean()
        export_grid(grid, output / f"{grid.name}_DDK7_LE_INTERP.nc")

    mean = grace_grid2mean(interpolated)
    mean.name = "ENSEMBLE"
    filtered = apply_mssa_filter(mean, window_size=13, n_components=8, n_neigh=3, dist_neigh=2)

    filtered.remove_mean()
    export_grid(filtered, output / "ENSEMBLE_MSSA.nc")


# MSSA restart: options and run metadata stay separate from scientific processing.
def restore_options(arguments: argparse.Namespace) -> None:
    """
    Restores the scientific settings recorded by a previous run.
    """

    if arguments.resume is None:

        return

    saved_options = json.loads((arguments.resume / "options.json").read_text())

    for key, value in saved_options.items():

        if key not in {"output", "resume"}:

            setattr(arguments, key, value)

    arguments.data_root = Path(arguments.data_root)
    arguments.end_date = dt.date.fromisoformat(arguments.end_date) if arguments.end_date else None
    arguments.output = arguments.resume


# MSSA restart: validate provenance before checkpoint deserialization.
def initialize_run(arguments: argparse.Namespace) -> tuple[Path, TextIO]:
    """
    Locks a run directory and records or validates its input and source hashes.
    """

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = arguments.output or Path(mission_dir) / "pipeline_validation" / timestamp

    if not output.resolve().is_relative_to(Path(mission_dir).resolve()):

        raise ValueError("Outputs must remain below the configured mission root.")

    # MSSA restart: one writer owns the run, including manifest validation.
    output.mkdir(parents=True, exist_ok=arguments.resume is not None)
    run_lock = (output / ".restart.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in (arguments.data_root / "GSM", Path(input_cache_dir))
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and (directory.name == "GSM" or path.suffix in {".txt", ".nc", ".csv"})
        and "legacy_build" not in path.parts
    }

    workspace = Path(__file__).resolve().parents[1]
    toolbox = workspace / "pygfotoolbox"
    sources = [
        Path(__file__).resolve(),
        *sorted(toolbox.rglob("*.py")),
        *sorted((toolbox / "pyGFOToolbox").glob("*.tsv")),
    ]
    source_hashes = {
        str(path.relative_to(workspace)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }
    # MSSA restart: refuse changed inputs or code before loading checkpoint objects.

    for name, content in (("inputs", manifest), ("sources", source_hashes)):

        destination = output / f"{name}.json"

        if arguments.resume is not None:

            if json.loads(destination.read_text()) != content:

                raise ValueError(f"Resume requires unchanged {name}.")

        else:

            destination.write_text(json.dumps(content, indent=2) + "\n")

    if arguments.resume is None:

        (output / "options.json").write_text(
            json.dumps(vars(arguments), indent=2, default=str) + "\n"
        )
    print(f"Output: {output}", flush=True)

    return output, run_lock


def main() -> None:
    """
    Creates an isolated external run with immutable input hashes and offline download guards.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1, help="Global grid spacing in degrees.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pipeline", choices=("ddk5", "mssa", "both"), default="both")
    parser.add_argument("--ddk5-only", dest="pipeline", action="store_const", const="ddk5")
    parser.add_argument("--months", type=int, help="Bounded scientific diagnostic per centre.")
    parser.add_argument(
        "--end-date",
        type=dt.date.fromisoformat,
        help="Inclusive monthly epoch cutoff (YYYY-MM-DD), applied before quality filtering.",
    )
    parser.add_argument("--output", type=Path, help="Fresh directory below the mission root.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Monthly Data directory; defaults to the registered snapshot or latest download.",
    )
    parser.add_argument(
        "--without-gia", action="store_true", help="Explicit uncorrected diagnostic."
    )
    # MSSA restart: restore recorded options before validating the command.
    parser.add_argument("--resume", type=Path, help="Resume a trusted local checkpoint run.")
    arguments = parser.parse_args()
    restore_options(arguments)

    if arguments.data_root is None:

        selected = os.environ.get("GRACE_PIPELINE_DATA_ROOT")
        arguments.data_root = Path(selected) if selected else default_data_root(Path(mission_dir))
    arguments.data_root = arguments.data_root.resolve()

    if arguments.workers < 1 or arguments.interval <= 0 or 180 % arguments.interval != 0:

        parser.error("Workers must be positive; grid spacing must divide 180 degrees.")

    if arguments.months is not None and (
        arguments.months < 2 or (arguments.pipeline != "ddk5" and arguments.months < 26)
    ):

        parser.error("Use at least two epochs for DDK5 or 26 for M-SSA.")

    if not arguments.without_gia:

        with xr.open_dataset(
            Path(input_cache_dir) / "Tellus_GIA_L3_PELTIER_ICE6G-D_1-DEG_v1.0.nc"
        ) as model:

            if model.GIA_mass_rate_0km_smooth.attrs.get("units") != "m/year":

                raise ValueError("The selected GIA variable must have units m/year.")

    output, run_lock = initialize_run(arguments)

    with ExitStack() as stack:

        stack.enter_context(patch.object(os, "cpu_count", return_value=arguments.workers))

        for module in (
            "pyGFOToolbox.correction.low_degrees",
            "pyGFOToolbox.correction.gia_signal",
        ):

            stack.enter_context(patch(f"{module}.download_data", cached_download))

        # MSSA restart: enable storage only within this pipeline invocation.
        token = checkpoint_root.set(output / "checkpoints")
        stack.callback(checkpoint_root.reset, token)
        run_pipeline(arguments, output)

    (output / "SUCCESS").write_text("All requested exports passed finite and reload checks.\n")
    run_lock.close()
    register_completed_run(Path(mission_dir), output)


if __name__ == "__main__":

    main()
