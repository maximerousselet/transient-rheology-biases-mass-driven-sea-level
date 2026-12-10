"""
Checks portable GRACE array hashes, exact file identity, study selection and CLI failure modes.
"""

import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

WORKSPACE = Path(__file__).resolve().parents[1]
PYTHON = WORKSPACE / "workspace_venv/bin/python"
CLI = WORKSPACE / "python_scripts/hash_grace_products.py"


@pytest.fixture(name="hashes")
def hashes_fixture(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """
    Imports the shared helper using the established workspace-script module convention.
    """

    monkeypatch.syspath_prepend(str(WORKSPACE / "python_scripts"))
    return importlib.import_module("grace_product_hashes")


def product(root: Path, offset: float = 0, history: str = "first") -> Path:
    """
    Writes a small dated physical field under the same logical basename in independent roots.
    """

    path = root / "CSR_DDK5.nc"
    root.mkdir(parents=True, exist_ok=True)
    field = xr.DataArray(
        np.arange(18, dtype=np.float32).reshape(3, 2, 3) + np.float32(offset),
        dims=("time", "lat", "lon"),
        coords={
            "time": np.array(["2003-01-15", "2004-01-15", "2005-01-15"], dtype="datetime64[s]"),
            "lat": [-45.0, 45.0],
            "lon": [0.0, 120.0, 240.0],
        },
        attrs={"units": "mm"},
    )
    xr.Dataset({"ewh": field}, attrs={"history": history}).to_netcdf(path, engine="scipy")
    return path


def test_container_difference_and_numeric_offset(tmp_path: Path, hashes: ModuleType) -> None:
    """
    Separates metadata-only file changes from real, constant-in-time physical offsets.
    """

    a, b = product(tmp_path / "a"), product(tmp_path / "b", history="other machine")
    first = hashes.build_manifest([hashes.ProductInput(a)])
    second = hashes.build_manifest([hashes.ProductInput(b)])
    differences, notes = hashes.compare_manifests(first, second)
    assert differences == []
    assert notes == ["CSR_DDK5.nc: file bytes differ."]
    c = product(tmp_path / "c", offset=0.4)
    differences, unused_notes = hashes.compare_manifests(
        first, hashes.build_manifest([hashes.ProductInput(c)])
    )
    assert len(differences) == 1 and "ewh" in differences[0]


@pytest.mark.parametrize("change", ["units", "dtype", "coordinates", "dates"])
def test_scientific_contract_changes(tmp_path: Path, change: str, hashes: ModuleType) -> None:
    """
    Rejects equal-looking values with changed units, precision or geographic/temporal coordinates.
    """

    a, b = product(tmp_path / "a"), product(tmp_path / "b")

    with xr.open_dataset(b) as source:

        dataset = source.load()

    if change == "units":

        dataset.ewh.attrs["units"] = "m"

    elif change == "dtype":

        dataset["ewh"] = dataset.ewh.astype(np.float64)

    elif change == "coordinates":

        dataset = dataset.assign_coords(lon=dataset.lon + 1)

    else:

        dataset = dataset.assign_coords(time=dataset.time + np.timedelta64(1, "D"))
    dataset.to_netcdf(b, engine="scipy")
    differences, unused_notes = hashes.compare_manifests(
        hashes.build_manifest([hashes.ProductInput(a)]),
        hashes.build_manifest([hashes.ProductInput(b)]),
    )
    assert differences


def test_chunk_size_and_endian_independence(hashes: ModuleType) -> None:
    """
    Preserves canonical array identities across I/O block boundaries and machine byte order.
    """

    values = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
    variable = xr.Variable(("time", "lat", "lon"), values, attrs={"units": "mm"})
    other = xr.Variable(variable.dims, values.astype(">f4"), attrs=variable.attrs)
    assert hashes.array_fingerprint(variable, 8) == hashes.array_fingerprint(other, 10000)
    assert hashes.array_fingerprint(xr.Variable((), 4.0))["shape"] == []
    assert hashes.array_fingerprint(xr.Variable("label", ["a", "longer"]))["dtype"] == "utf8"


def test_registered_and_exact_study_selection(tmp_path: Path, hashes: ModuleType) -> None:
    """
    Hashes the actual selected inputs and detects replacements after a historical study ran.
    """

    path = product(tmp_path / "producer")
    reference = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    mission = tmp_path / "mission"
    (mission / "processed").mkdir(parents=True)
    (mission / "processed/current.json").write_text(
        json.dumps({"branches": {"ddk5": {"files": [reference]}}})
    )
    study = tmp_path / "study"
    revision = study / "revisions/selected"
    (revision / "tasks").mkdir(parents=True)
    (study / "current.json").write_text(
        json.dumps({"revision": {"path": "revisions/selected/revision.json"}})
    )
    (revision / "revision.json").write_text(
        json.dumps({"runtime": {"source:load_models": "producer-code"}})
    )
    (revision / "study.json").write_text('{"requested_task_ids":["a","b"]}')

    for task in ("a", "b"):

        (revision / f"tasks/{task}.json").write_text(json.dumps({"product": {"source": reference}}))
    selected = hashes.study_products(study)
    assert selected == hashes.registered_products(mission)
    assert len(selected) == 1
    assert hashes.study_evidence(study)["runtime"] == {"source:load_models": "producer-code"}
    manifest = hashes.build_manifest(selected)
    assert hashes.compare_manifests(manifest, manifest) == ([], [])
    manifest["study"] = hashes.study_evidence(study)
    changed = json.loads(json.dumps(manifest))
    changed["study"]["runtime"]["source:load_models"] = "different recorded code"
    differences, notes = hashes.compare_manifests(manifest, changed)
    assert not differences and any("source:load_models" in note for note in notes)
    path.touch()
    path.write_bytes(path.read_bytes() + b"changed container bytes")
    changed = hashes.build_manifest(selected)
    differences, unused_notes = hashes.compare_manifests(manifest, changed)
    assert any("recorded study/registration" in difference for difference in differences)


def test_source_changes_during_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hashes: ModuleType
) -> None:
    """
    Refuses a manifest that might mix different producer states during concurrent processing.
    """

    path = product(tmp_path)
    original = hashes.canonical_bytes
    touched = False

    def changing(values: np.ndarray) -> bytes:
        """
        Simulates an external producer touching a selected input during array reads.
        """

        nonlocal touched

        if not touched:

            path.touch()
            touched = True
        return original(values)

    monkeypatch.setattr(hashes, "canonical_bytes", changing)

    with pytest.raises(ValueError, match="changed while hashing"):

        hashes.fingerprint(hashes.ProductInput(path))


def test_manifest_validation(tmp_path: Path, hashes: ModuleType) -> None:
    """
    Rejects truncated inventories rather than silently passing an empty or edited comparison.
    """

    manifest = hashes.build_manifest([hashes.ProductInput(product(tmp_path))])
    broken = json.loads(json.dumps(manifest))
    broken["products"]["CSR_DDK5.nc"]["arrays"].pop("ewh")

    with pytest.raises(ValueError, match="checksum"):

        hashes.compare_manifests(manifest, broken)

    with pytest.raises(ValueError):

        hashes.compare_manifests(manifest, {"schema": hashes.SCHEMA, "products": {}})


def test_cli_comparison_and_no_overwrite(tmp_path: Path) -> None:
    """
    Exercises the real executable, scientific/strict comparison exits and safe output ownership.
    """

    manifests = []

    for label in ("a", "b"):

        path = product(tmp_path / label, history=label)
        destination = tmp_path / f"{label}.json"
        result = subprocess.run(
            [str(PYTHON), str(CLI), "hash", "--file", str(path), "--output", str(destination)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        manifests.append(destination)
    command = [str(PYTHON), str(CLI), "compare", *map(str, manifests)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "max_abs=0" in result.stdout
    assert (
        subprocess.run([*command, "--strict-bytes"], capture_output=True, check=False).returncode
        == 2
    )
    original = manifests[0].read_bytes()
    result = subprocess.run(
        [str(PYTHON), str(CLI), "hash", "--file", str(path), "--output", str(manifests[0])],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2 and manifests[0].read_bytes() == original


def test_ddk5_selection_preserves_unrelated_mssa(tmp_path: Path, hashes: ModuleType) -> None:
    """
    Fingerprints only DDK5 when an unrelated registered MSSA path is unavailable.
    """

    path = product(tmp_path / "ddk5")
    registration = tmp_path / "processed"
    registration.mkdir()
    (registration / "current.json").write_text(
        json.dumps(
            {
                "branches": {
                    "ddk5": {
                        "files": [
                            {
                                "path": str(path),
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            }
                        ]
                    },
                    "mssa": {"files": [{"path": "/missing/ENSEMBLE_MSSA.nc", "sha256": "unused"}]},
                }
            }
        ),
        encoding="utf-8",
    )
    selected = hashes.registered_products(tmp_path, "ddk5")
    assert len(selected) == 1
    assert hashes.build_manifest(selected)["products"]

    with pytest.raises(ValueError, match="Missing registered"):

        hashes.registered_products(tmp_path, "unknown")


def test_numerical_offset_and_tolerance(tmp_path: Path, hashes: ModuleType) -> None:
    """
    Quantifies a known offset while preserving identical ocean slopes and tolerance decisions.
    """

    first = product(tmp_path / "a")
    second = product(tmp_path / "b", offset=0.5)
    failures, reports = hashes.numerical_comparison(
        {first.name: first}, {second.name: second}, 0, 0
    )
    assert failures and any("bias=0.5, rms=0.5, max_abs=0.5" in line for line in reports)
    failures, reports = hashes.numerical_comparison(
        {first.name: first}, {second.name: second}, 0.5, 0
    )
    assert not failures
    assert any("ocean EWH trend" in line for line in reports)

    with pytest.raises(ValueError, match="same file"):

        hashes.numerical_comparison({first.name: first}, {first.name: first}, 0, 0)
