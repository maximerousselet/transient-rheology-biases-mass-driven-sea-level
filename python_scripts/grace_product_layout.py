"""
Publishes verified GRACE product collections without moving or recalculating monthly solutions.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import xarray as xr

from pyGFOToolbox.config import mission_dir

Json = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
CENTRES = ("CSR", "GFZ", "JPL", "ITSG")
PRODUCTS = {
    "ddk5": tuple(f"{centre}_DDK5.nc" for centre in CENTRES),
    "mssa": (*tuple(f"{centre}_DDK7_LE_INTERP.nc" for centre in CENTRES), "ENSEMBLE_MSSA.nc"),
}

__all__ = [
    "read_object",
    "file_record",
    "verify_export",
    "verified_run",
    "verify_legacy_raw_inputs",
    "publish_collection",
    "default_data_root",
    "register_products",
    "register_completed_run",
]


def read_object(path: Path) -> dict[str, Json]:
    """
    Requires a JSON object at a retained provenance boundary.
    """

    value: Json = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):

        raise ValueError(f"Expected a JSON object: {path}.")
    return value


def file_record(path: Path) -> dict[str, Json]:
    """
    Records an existing file identity with bounded hashing memory.
    """

    with path.open("rb") as stream:

        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest, "bytes": path.stat().st_size}


def default_data_root(mission: Path) -> Path:
    """
    Uses the registered collection's snapshot, then the latest successful download or legacy Data.
    """

    selected = mission / "processed/current.json"

    if selected.is_file():

        raw = read_object(selected).get("data_root")

        if not isinstance(raw, str):

            raise ValueError(f"Registered collection has no common raw snapshot: {selected}.")
        return Path(raw)
    snapshots = sorted(
        path.parent / "Data" for path in (mission / "monthly_downloads").glob("*/SUCCESS")
    )
    return snapshots[-1] if snapshots else mission / "Data"


def verify_export(path: Path) -> None:
    """
    Checks processing declarations and finite fields on the native one-degree grid.
    """

    with xr.open_dataset(path) as dataset:

        processing = dataset.attrs.get("processing", "")

        if (
            dataset.attrs.get("processing_revision") != "gia-before-filtering-v2"
            or "TN-14" not in processing
            or "PELTIER" not in processing
        ):

            raise ValueError(f"Invalid GRACE processing evidence: {path}.")

        if (
            dataset.ewh.dims != ("time", "lat", "lon")
            or (dataset.sizes["lat"], dataset.sizes["lon"]) != (180, 360)
            or dataset.sizes["time"] < 26
            or not np.isfinite(dataset.ewh.values).all()
        ):

            raise ValueError(f"Invalid native GRACE product: {path}.")


def verify_legacy_raw_inputs(run: Path, data_root: Path) -> int:
    """
    Verifies every retained legacy monthly input against an explicitly selected raw directory.
    """

    manifest = read_object(run / "inputs.json")
    monthly = {name: digest for name, digest in manifest.items() if name.startswith("Data/GSM/")}

    if not monthly:

        raise ValueError("Legacy registration requires a retained Data/GSM input manifest.")
    root = data_root.resolve()

    for name, digest in monthly.items():

        path = (root / Path(name).relative_to("Data")).resolve()

        if not path.is_relative_to(root) or not isinstance(digest, str):

            raise ValueError(f"Invalid legacy raw input record: {name}.")

        if file_record(path)["sha256"] != digest:

            raise ValueError(f"Legacy raw input checksum differs: {path}.")
    return len(monthly)


def verified_run(
    run: Path, branch: str, mission: Path, data_root: Path | None = None
) -> dict[str, Json]:
    """
    Checks native complete exports and retains their actual producer sidecars.
    """

    run = run.resolve()

    if not run.is_relative_to(mission.resolve()) or not (run / "SUCCESS").is_file():

        raise ValueError(f"Expected a completed run beneath the mission root: {run}.")
    options = read_object(run / "options.json")

    if (
        options.get("interval") != 1
        or options.get("months") is not None
        or options.get("without_gia") is not False
        or options.get("pipeline") not in {branch, "both"}
    ):

        raise ValueError(f"Expected full-period, one-degree, GIA-corrected {branch}: {run}.")
    raw = options.get("data_root")
    evidence: dict[str, Json] = {}

    if raw is None and data_root is not None:

        evidence["legacy_raw_inputs_verified"] = verify_legacy_raw_inputs(run, data_root)
        raw = str(data_root.resolve())

    if not isinstance(raw, str):

        raise ValueError("Run has no raw input location; supply --data-root for legacy runs.")

    if data_root is not None and Path(raw).resolve() != data_root.resolve():

        raise ValueError("Explicit raw input location differs from the producer declaration.")
    coverage = read_object(run / "coverage.json")

    for centre in CENTRES:

        record = coverage.get(centre)

        if not isinstance(record, dict) or record.get("degree") != 96:

            raise ValueError(f"Expected degree-96 coverage for {centre}: {run}.")

    for name in PRODUCTS[branch]:

        verify_export(run / name)
    return {
        "branch": branch,
        **evidence,
        "data_root": raw,
        "end_date": options.get("end_date"),
        "input_signature": file_record(run / "inputs.json")["sha256"],
        "retained_sidecars": True,
        "files": [file_record(run / name) for name in PRODUCTS[branch]],
        "sidecars": [
            file_record(run / name)
            for name in ("coverage.json", "options.json", "inputs.json", "sources.json", "SUCCESS")
        ],
    }


def register_products(mission: Path, runs: dict[str, Path], data_root: Path | None = None) -> Path:
    """
    Publishes immutable collection evidence and atomically selects it without modifying old runs.
    """

    if not runs or not set(runs).issubset(PRODUCTS):

        raise ValueError("Register at least one DDK5 or MSSA branch.")
    verified = {
        branch: verified_run(run, branch, mission, data_root) for branch, run in runs.items()
    }
    directory = mission / "processed"
    directory.mkdir(parents=True, exist_ok=True)

    with (directory / ".registration.lock").open("a") as lock:

        fcntl.flock(lock, fcntl.LOCK_EX)
        current = directory / "current.json"
        previous: dict[str, Json] = read_object(current) if current.is_file() else {}
        branches = previous.get("branches", {})

        if not isinstance(branches, dict):

            raise ValueError("Invalid registered GRACE branches.")
        branches.update(verified)

        if len(verified) == 2 and any(
            len({str(record[key]) for record in verified.values()}) != 1
            for key in ("data_root", "end_date", "input_signature")
        ):

            raise ValueError("Register DDK5 and MSSA with identical inputs and the same cutoff.")
        return publish_collection(directory, branches, next(iter(verified.values()))["data_root"])


def publish_collection(directory: Path, branches: dict[str, Json], data_root: Json) -> Path:
    """
    Writes a content-addressed inventory before atomically updating its current selection.
    """

    inventory = {
        "root": str(directory.resolve().parents[1]),
        "grace_runs": [branches[key] for key in ("ddk5", "mssa") if key in branches],
    }
    content = json.dumps(inventory, sort_keys=True, indent=2) + "\n"
    identity = hashlib.sha256(content.encode()).hexdigest()
    snapshot = directory / "collections" / identity
    snapshot.mkdir(parents=True, exist_ok=True)
    destination = snapshot / "inventory.json"

    if destination.exists() and destination.read_text() != content:

        raise ValueError("Immutable GRACE inventory differs from its content identity.")

    if not destination.exists():

        destination.write_text(content, encoding="utf-8")
    temporary = directory / f".current-{uuid4().hex}.json"
    temporary.write_text(
        json.dumps(
            {
                "branches": branches,
                "data_root": data_root,
                "inventory": str(destination.relative_to(directory)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, directory / "current.json")
    return destination


def register_completed_run(mission: Path, run: Path) -> None:
    """
    Registers native full-period production runs while leaving scientific diagnostics unselected.
    """

    options = read_object(run / "options.json")

    if (
        options.get("interval") != 1
        or options.get("months") is not None
        or options.get("without_gia") is not False
    ):

        return
    pipeline = options.get("pipeline")
    runs = {branch: run for branch in PRODUCTS if pipeline in {branch, "both"}}
    inventory = register_products(mission, runs)
    print(f"Registered GRACE products: {inventory}", flush=True)


def main() -> None:
    """
    Registers existing cluster products without rerunning GRACE processing.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission-root", type=Path)
    parser.add_argument("--ddk5-run", type=Path, required=True)
    parser.add_argument("--mssa-run", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Verify legacy Data/GSM manifest hashes at this raw directory.",
    )
    arguments = parser.parse_args()
    mission = arguments.mission_root

    if mission is None:

        mission = Path(mission_dir)
    print(
        register_products(
            mission,
            {"ddk5": arguments.ddk5_run, "mssa": arguments.mssa_run},
            arguments.data_root,
        )
    )


if __name__ == "__main__":

    main()
