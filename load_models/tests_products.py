"""
Verifies atomic publication, exact complex reload and persisted scientific identities.
"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_contracts import compact_fixture

from load_models import jobs, products
from load_models.contracts import (
    BatchPolicy,
    CompactRunResult,
    EwhReference,
    HarmonicConvention,
    HistoryPolicy,
    InputProvenance,
    ModelSelection,
    NormalizationReport,
    NormalizationStep,
    ReconstructionSettings,
    ResponseSource,
    RunInputs,
    RunResult,
    RunSpec,
    SpatialPolicy,
    StageDiagnostics,
    StageResult,
    TimeAxis,
    TimePolicy,
)
from load_models.locking import kernel_lock
from load_models.product_codec import array_digest, disk_writer
from load_models.products import (
    digest_file,
    payload_digest,
    read_result,
    result_directory,
    write_result,
)


def synthetic_result(directory: Path) -> RunResult:
    """
    Constructs small self-contained payloads with independently known complex values.
    """

    path = directory / "input.txt"
    path.write_bytes(b"immutable analytic input\n")
    source = InputProvenance(
        path,
        digest_file(path),
        path.stat().st_size,
        "synthetic",
        "analytic fixture",
        (),
    )
    response = ResponseSource(source, source, "analytic association", True)
    model = ModelSelection(response, response, "synthetic")
    reference = EwhReference(
        xr.DataArray([-0.1, -0.2], dims="degree", attrs={"units": "1"}),
        earth_radius_m=6.4e6,
        earth_density_kg_m3=5500,
        water_density_kg_m3=1000,
        provenance=source,
        reference_frame="synthetic",
    )
    spec = RunSpec(
        "analytic",
        "trend",
        RunInputs((source,), model, reference, reference, "known removed", "known retained"),
        HarmonicConvention("synthetic"),
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0),
            TimePolicy(2),
            SpatialPolicy(2, (0,), (0,), 1e-10),
        ),
    )
    values = xr.DataArray(
        np.array([[1 + 2j, -3 - 4j], [0j, complex(-0.0, 0.0)]]),
        dims=("frequency", "term"),
        coords={
            "frequency": [0.1, 0.2],
            "term": np.array(["C10", "S11"], dtype=object),
        },
        name="coefficients",
        attrs={
            "units": "mm",
            "enabled": True,
            "nullable": None,
            "vector": np.array([1, 2], dtype=np.int16),
        },
    )
    diagnostics = StageDiagnostics(
        xr.Dataset({"rank": ("frequency", np.array([4, 4], dtype=np.int16))}),
        xr.Dataset({"ocean": ("point", [True, False])}),
        xr.Dataset({"residual": values}),
    )
    stages = tuple(
        StageResult(
            stage,
            values.copy(deep=True),
            diagnostics,
            spec.convention,
            reference,
            (source,),
        )
        for stage in ("pole_tide", "reestimation", "degree_one", "leakage")
    )
    axis = TimeAxis(
        xr.Dataset(coords={"time": np.array(["2003-01-01", "2003-02-01"], dtype="datetime64[ns]")}),
        "synthetic",
    )
    report = NormalizationReport(
        1, (NormalizationStep(1, 1, 1, 0, "a" * 64, "b" * 64),), True, "converged"
    )
    return RunResult(spec, axis, stages, report, xr.Dataset({"complex_product": values}))


def test_exact_complex_reload(tmp_path: Path) -> None:
    """
    All payloads, coordinates, metadata and dtypes survive without complex or object pickle.
    """

    result = synthetic_result(tmp_path)
    path = write_result(result, tmp_path / "outputs")
    loaded = read_result(path, result.spec)
    assert payload_digest(loaded) == payload_digest(result)
    xr.testing.assert_identical(loaded.products, result.products)
    xr.testing.assert_identical(loaded.time_axis.coordinates, result.time_axis.coordinates)

    for actual, expected in zip(loaded.stages, result.stages, strict=True):

        xr.testing.assert_identical(actual.coefficients, expected.coefficients)
        xr.testing.assert_identical(actual.diagnostics.auxiliary, expected.diagnostics.auxiliary)

    for sidecar in (path / "arrays").glob("*.npy"):

        stored = np.load(sidecar, allow_pickle=False)
        assert stored.dtype.kind not in ("c", "O")

    with pytest.raises(FileExistsError):

        write_result(result, tmp_path / "outputs")


@pytest.mark.parametrize(
    "damage", ["array", "inventory", "extra", "marker", "configuration", "source"]
)
def test_resume_rejects_damage(tmp_path: Path, damage: str) -> None:
    """
    File existence alone never establishes a resumable matching result.
    """

    result = synthetic_result(tmp_path)
    path = write_result(result, tmp_path / "outputs")
    expected = result.spec

    if damage == "array":

        next((path / "arrays").glob("*.npy")).write_bytes(b"corrupt")

    elif damage == "inventory":

        (path / "checksums.json").write_text("{}", encoding="utf-8")

    elif damage == "extra":

        (path / "extra.txt").write_text("extra", encoding="utf-8")

    elif damage == "marker":

        (path / "complete.json").unlink()

    elif damage == "configuration":

        expected = replace(expected, mode="monthly")

    else:

        expected.inputs.sources[0].path.write_text("changed", encoding="utf-8")

    with pytest.raises((ValueError, FileNotFoundError)):

        read_result(path, expected)


def test_unconverged_and_collision(tmp_path: Path) -> None:
    """
    Invalid results and concurrent ownership never create a completion directory.
    """

    result = synthetic_result(tmp_path)
    root = tmp_path / "outputs"

    with pytest.raises(ValueError, match="unconverged"):

        write_result(
            replace(result, normalization=replace(result.normalization, converged=False)),
            root,
        )

    destination = result_directory(result.spec, root)
    destination.parent.mkdir(parents=True)
    lock = destination.with_name(destination.name + ".publish.lock")

    with kernel_lock(lock), pytest.raises(BlockingIOError):

        write_result(result, root)

    assert not destination.exists()
    assert lock.exists()


def test_runtime_mismatch(tmp_path: Path) -> None:
    """
    Changed implementation identities reject strict result reload.
    """

    result = synthetic_result(tmp_path)
    path = write_result(result, tmp_path / "outputs")
    marker_path = path / "complete.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["runtime"]["source:load_models"] = "changed"
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    with pytest.raises(ValueError, match="identity"):

        read_result(path, result.spec)


def test_failed_serialization_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An interrupted writer removes only its own temporary files and releases its lock.
    """

    result = synthetic_result(tmp_path)
    root = tmp_path / "outputs"
    destination = result_directory(result.spec, root)
    monkeypatch.setattr(products, "write_payload", Mock(side_effect=OSError("disk failure")))

    with pytest.raises(OSError, match="disk failure"):

        write_result(result, root)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == [
        destination.with_name(destination.name + ".publish.lock")
    ]


def test_cartesian_selection_identity(tmp_path: Path) -> None:
    """
    Explicit model and load products deduplicate repeats and produce order-independent task IDs.
    """

    spec = synthetic_result(tmp_path).spec
    tasks = jobs.build_task_selections(
        (spec.inputs, spec.inputs),
        ("monthly", "trend"),
        (spec.settings,),
        spec.convention,
    )
    reverse = jobs.build_task_selections(
        (spec.inputs,), ("trend", "monthly"), (spec.settings,), spec.convention
    )
    assert len(tasks) == 2
    assert tuple(task.task_id for task in tasks) == tuple(task.task_id for task in reverse)


def test_compact_publication(tmp_path: Path) -> None:
    """
    Compact output reloads exactly and batch widths do not change scientific resume identity.
    """

    result = compact_fixture(tmp_path)
    root = tmp_path / "outputs"
    path = write_result(result, root)
    loaded = read_result(path, result.spec)
    assert isinstance(loaded, CompactRunResult)
    assert payload_digest(loaded) == payload_digest(result)
    assert json.loads((path / "complete.json").read_text())["schema_version"] == 2
    alternate = replace(result, execution=BatchPolicy(1, 2, 3))
    assert result_directory(alternate.spec, root) == path
    assert read_result(path, alternate.spec).execution == result.execution
    xr.testing.assert_identical(loaded.payload.fields, result.payload.fields)
    xr.testing.assert_identical(loaded.payload.observations, result.payload.observations)

    with pytest.raises(ValueError, match="identity"):

        read_result(path, result.spec.scientific)

    with pytest.raises(FileExistsError):

        write_result(alternate, root)


@pytest.mark.parametrize("damage", ["array", "extra", "marker", "source", "symlink"])
def test_compact_damage(tmp_path: Path, damage: str) -> None:
    """
    Schema two retains strict source, inventory and completion verification.
    """

    result = compact_fixture(tmp_path)
    path = write_result(result, tmp_path / "outputs")

    if damage == "array":

        next((path / "arrays").glob("*.npy")).write_bytes(b"damaged")

    elif damage == "extra":

        (path / "unexpected").write_text("extra")

    elif damage == "marker":

        (path / "complete.json").unlink()

    elif damage == "source":

        result.spec.scientific.inputs.sources[0].path.write_bytes(b"changed")

    else:

        sidecar = next((path / "arrays").glob("*.npy"))
        target = tmp_path / "copied.npy"
        target.write_bytes(sidecar.read_bytes())
        sidecar.unlink()
        sidecar.symlink_to(target)

    with pytest.raises((ValueError, FileNotFoundError)):

        read_result(path, result.spec)


def test_codec_deduplicates_strided_arrays(tmp_path: Path) -> None:
    """
    Equal values share an explicit sidecar reference, including noncontiguous views.
    """

    values = np.arange(400000, dtype=np.float32).reshape(1000, 400)[:, ::2]
    write = disk_writer(tmp_path / "arrays")
    first = write(values)
    assert write(values.copy()) == first
    assert array_digest(values) == array_digest(values.copy())
    assert len(list((tmp_path / "arrays").iterdir())) == 1
    changed = values.copy()
    changed[-1, -1] += 1
    assert write(changed) != first


def test_compact_cleanup_and_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Failed compact publication cleans only owned staging and preserves foreign locks.
    """

    result = compact_fixture(tmp_path)
    root = tmp_path / "outputs"
    destination = result_directory(result.spec, root)
    monkeypatch.setattr(products, "write_payload", Mock(side_effect=OSError("disk failure")))

    with pytest.raises(OSError, match="disk failure"):

        write_result(result, root)

    lock = destination.with_name(destination.name + ".publish.lock")
    assert list(destination.parent.iterdir()) == [lock]

    with kernel_lock(lock), pytest.raises(BlockingIOError):

        write_result(result, root)

    assert lock.exists()


@pytest.mark.parametrize("field", ["native_grid", "observations"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_compact_publication(tmp_path: Path, field: str, invalid: float) -> None:
    """
    Rejects invalid saved grids and original observations before publishing a success marker.
    """

    result = compact_fixture(tmp_path)

    if field == "observations":

        result.payload.observations.original.values[0, 0, 0] = invalid

    else:

        masks = result.payload.masks
        grid = xr.DataArray(
            np.full(
                (len(result.sampling.dates), masks.sizes["lat"], masks.sizes["lon"]),
                invalid,
                np.float32,
            ),
            dims=("date", "lat", "lon"),
            coords={"date": result.sampling.dates, "lat": masks.lat, "lon": masks.lon},
            attrs={"units": "mm"},
        )
        result = replace(result, payload=replace(result.payload, native_grid=grid))

    root = tmp_path / "invalid-products"

    with pytest.raises(ValueError):

        write_result(result, root)

    assert not list(root.rglob("complete.json"))


@pytest.mark.parametrize("suffix", [".worker.lock", ".publish.lock"])
def test_lock_release_after_sigkill(tmp_path: Path, suffix: str) -> None:
    """
    Rejects a live competing owner and releases its kernel lock after uncatchable termination.
    """

    path = tmp_path / f"owned{suffix}"
    code = """
import sys
import time
from pathlib import Path
from load_models.locking import kernel_lock
with kernel_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    time.sleep(60)
"""

    with subprocess.Popen(
        [str(jobs.workspace_python()), "-c", code, str(path)], stdout=subprocess.PIPE, text=True
    ) as process:

        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"

        with pytest.raises(BlockingIOError), kernel_lock(path):

            pytest.fail("A live kernel lock was acquired twice.")

        process.kill()
        process.wait(timeout=5)

    with kernel_lock(path):

        assert path.is_file()


def test_threshold_hyperparameter_roundtrip(tmp_path: Path) -> None:
    """
    Preserves a nondefault fixed threshold through publication/reload and rejects relabelled masks.
    """

    result = compact_fixture(tmp_path)
    scientific = result.spec.scientific
    scientific = replace(
        scientific,
        settings=replace(
            scientific.settings,
            spatial=replace(scientific.settings.spatial, threshold_mm_per_year=6.0),
        ),
    )
    result = replace(result, spec=replace(result.spec, scientific=scientific))

    for name in ("degree_one", "leakage"):

        result.payload.masks[name].attrs["threshold_mm_per_year"] = 6.0

    root = tmp_path / "products"
    restored = read_result(write_result(result, root), result.spec)
    assert restored.spec.scientific.settings.spatial.threshold_mm_per_year == 6.0
    assert all(
        restored.payload.masks[name].attrs["threshold_mm_per_year"] == 6.0
        for name in ("degree_one", "leakage")
    )
    restored.payload.masks.leakage.attrs["threshold_mm_per_year"] = 12.0

    with pytest.raises(ValueError, match="Trial masks"):

        products.validate_result(restored)


@pytest.mark.parametrize("compact", [False, True])
def test_nonconverged_result_round_trip(tmp_path: Path, compact: bool) -> None:
    """
    Retains capped scientific fields and truthful nonconvergence through publication and reload.
    """

    result: RunResult | CompactRunResult = (
        compact_fixture(tmp_path) if compact else synthetic_result(tmp_path)
    )
    report = result.normalization
    measured = 2 * report.target_mm_per_year
    steps = tuple(
        replace(
            report.steps[-1],
            trial=trial,
            processed_trend_mm_per_year=measured,
            residual_mm_per_year=measured - report.target_mm_per_year,
        )
        for trial in range(1, 4)
    )
    result = replace(
        result,
        normalization=replace(report, steps=steps, converged=False, reason="trial_limit"),
    )
    root = tmp_path / "outputs"
    destination = write_result(result, root)
    restored = read_result(destination, result.spec)
    assert restored.normalization == result.normalization
    assert not restored.normalization.converged
    assert restored.normalization.steps[-1].processed_trend_mm_per_year == measured
    assert payload_digest(restored) == payload_digest(result)

    for invalid in (
        replace(result.normalization, steps=steps[:2]),
        replace(result.normalization, converged=True, reason="converged"),
        replace(result.normalization, reason="stagnation"),
    ):

        with pytest.raises(ValueError):

            write_result(replace(result, normalization=invalid), tmp_path / "invalid")
