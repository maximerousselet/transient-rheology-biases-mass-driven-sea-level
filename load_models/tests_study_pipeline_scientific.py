"""
Publishes fresh coupled 20-degree/L=8 studies using audited GRACE, real ALNA and pinned DDK.
"""

import importlib
import os
import signal
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import xarray as xr

from load_models import studies
from load_models.compact import validate_compact
from load_models.contracts import CompactRunResult, RunSpec
from load_models.histories import prepare_history
from load_models.inputs import load_inputs
from load_models.jobs import THREAD_ENVIRONMENT
from load_models.love_numbers import load_response
from load_models.products import payload_digest, read_verified_result, runtime_identity
from load_models.study_execution import task_spec
from load_models.study_preparation import (
    CoverageRequest,
    coverage_for_dates,
)
from load_models.study_records import (
    FileRef,
    Json,
    atomic_json,
    decode,
    file_ref,
    json_value,
    mapping,
    read_json,
    wire,
)
from load_models.worker_inputs import load_verified_inputs
from load_models.workflow_inputs import SourceLocations, audited_products, selected_inventory
from symbolic_base_models import output_directory

WORKSPACE = Path(__file__).resolve().parents[1]
PYTHON = WORKSPACE / "workspace_venv/bin/python"
BATCHES = (81, 8192, 64)


def objects(value: Json) -> list[dict[str, Json]]:
    """
    Checks object arrays at the pinned JSON inventory boundary.
    """

    assert isinstance(value, list)
    return [mapping(item) for item in value]


def absolute_ref(path: Path, role: str, citation: str) -> FileRef:
    """
    Pins real input bytes and retains an explicit interpretation.
    """

    return replace(file_ref(path, path.parent, role), path=str(path), citation=citation)


def command(script: str, arguments: list[str]) -> list[str]:
    """
    Uses absolute paths for the two implemented public workspace commands.
    """

    return [str(PYTHON), str(WORKSPACE / "python_scripts" / script), *arguments]


def invoke(script: str, arguments: list[str], log: Path, expected: int = 0) -> None:
    """
    Retains complete subprocess output, timing and numerical source identity checks.
    """

    started = time.monotonic()

    with log.open("w", encoding="utf-8") as stream:

        result = subprocess.run(
            command(script, arguments),
            cwd=WORKSPACE,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, **THREAD_ENVIRONMENT},
            check=False,
        )

    atomic_json(
        log.with_suffix(".timing.json"),
        {
            "wall_seconds": time.monotonic() - started,
            "exit_code": result.returncode,
            "scope": "CLI including preparation, dispatch, verification and publication",
        },
    )
    assert result.returncode == expected, f"See {log}: {log.read_text()[-6000:]}"


def run_arguments(config: Path, root: Path, backend: str) -> list[str]:
    """
    Selects identical scientific recipes with explicit execution-only batch controls.
    """

    arguments = [
        "run",
        "--config",
        str(config),
        "--output-root",
        str(root),
        "--backend",
        backend,
        "--measure-resources",
    ]

    if backend == "parallel":

        arguments.extend(["--workers", "2"])

    for name, value in zip(("harmonic", "frequency", "time"), BATCHES, strict=True):

        arguments.extend([f"--{name}-width", str(value)])

    return arguments


def producer_recipe(path: Path, name: str) -> None:
    """
    Makes the shipped execution recipe explicit for elastic and Maxwell load targets.
    """

    source = WORKSPACE / "alna/examples/coarse_study.json"
    value = mapping(read_json(source))
    value["study"] = name

    for reference in mapping(value["profiles"]).values():

        item = mapping(reference)
        item["path"] = str((source.parent / str(item["path"])).resolve())

    maxwell = objects(value["rheologies"])[0]
    elastic = {
        **maxwell,
        "name": "elastic-target",
        "components": {
            "viscous_component": False,
            "transient_component": False,
        },
    }
    value["rheologies"] = [elastic, maxwell]
    value["periods_years"] = json_value(
        {str(degree): np.geomspace(0.01, 10000, 16).tolist() for degree in range(1, 9)}
    )
    atomic_json(path, value)


def load_recipe(root: Path, collection_path: Path) -> Path:
    """
    Pins the full 72-hypothesis design with unchanged full physical time policies.
    """

    value = mapping(read_json(WORKSPACE / "load_models/examples/coarse_study.json"))
    products, sources = audited_products(
        root,
        SourceLocations(
            selected_inventory(output_directory("pygfotoolbox") / "GRACE(-FO)"),
            output_directory("pygfotoolbox") / "GRACE(-FO)",
            Path(
                importlib.import_module(
                    "pyGFOToolbox.processing.filter.filter_ddk"
                ).apply_ddk_filter_dir
            ),
            WORKSPACE / "load_models/examples/coarse_study.json",
        ),
    )
    value.update(
        {
            "study": root.name,
            "collection": wire(absolute_ref(collection_path, "collection", "Fresh W6 ALNA")),
            "products": products,
            "sources": sources,
        }
    )
    config = root / "full-recipe.json"
    atomic_json(config, value)
    plan = studies.plan_study(studies.read_recipe(config))
    assert not plan.pending_errors and plan.task_count == 72
    assert len({row.task_id for row in plan.hypotheses}) == 72
    atomic_json(root / "full-inventory.json", asdict(plan))
    return config


def selected_recipe(full: Path, path: Path, group: int = 0, pilot: bool = False) -> Path:
    """
    Declares three two-task studies covering all factors without claiming a full Cartesian run.
    """

    value = mapping(read_json(full))
    value["study"] = path.stem
    value["lia"] = [objects(value["lia"])[1 if group == 1 else 0]]
    value["frederikse"] = [("mean", "min", "max")[group]]
    collection = studies.read_collection(Path(str(mapping(value["collection"])["path"])))
    value["target_ids"] = [collection.targets[0 if group == 0 else 1].task_id]
    modes = objects(value["product_modes"])[2 * group : 2 * group + (1 if pilot else 2)]
    value["product_modes"] = json_value(modes)
    selectors = {str(mode["product"]) for mode in modes}
    value["products"] = [
        item for item in objects(value["products"]) if str(item["selector"]) in selectors
    ]
    atomic_json(path, value)
    return path


def read_study_result(root: Path, spec: RunSpec) -> tuple[CompactRunResult, Path]:
    """
    Audits the certified publication twice against one independently consumed numerical certificate.
    """

    completion = mapping(read_json(root / f"completions/{spec.task_id}.json"))
    path = root / str(completion["result"])
    certificate = decode(FileRef, completion["certificate"]).unverified_source()
    verified = load_verified_inputs(spec, certificate)
    result = read_verified_result(path, verified)
    assert isinstance(result, CompactRunResult)
    assert payload_digest(result) == payload_digest(read_verified_result(path, verified))
    return result, path


def verify_result(root: Path, task_id: str) -> tuple[CompactRunResult, dict[str, Json]]:
    """
    Rechecks publication and independently prepared original constraints and date support.
    """

    spec = task_spec(root, task_id)
    result, path = read_study_result(root, spec)
    validate_compact(result)
    inputs, unused_provenance = load_inputs(spec)
    history = prepare_history(spec, inputs)
    indices = np.searchsorted(
        history.axis.coordinates.observation.values, result.payload.observations.date.values
    )
    np.testing.assert_array_equal(
        result.payload.observations.original, history.observations[indices].reshape(-1, 9, 9)
    )
    np.testing.assert_array_equal(
        result.payload.constraints.contemporary_trend, history.trend.reshape(9, 9)
    )
    assert result.geometry == history.geometry
    assert (
        result.payload.fields.sizes["packed_row"] == result.payload.fields.sizes["packed_col"] == 9
    )
    assert result.normalization.converged == (
        abs(result.normalization.steps[-1].residual_mm_per_year) <= 0.001
    )
    record = mapping(read_json(root / f"tasks/{task_id}.json"))
    observation = next(
        item for item in objects(record["prepared_sources"]) if item["role"] == "contemporary"
    )

    coverage = decode(CoverageRequest, record["coverage"])

    with xr.open_dataset(root / str(observation["path"])) as dataset:

        assert (
            coverage_for_dates(
                dataset.time, 8, spec.settings.time, coverage.input.source_support
            ).input.sample_count
            == result.geometry.sample_count
        )
        assert dataset.time.values[0] < np.datetime64("2003-01-01")
        assert dataset.time.values[-1] > np.datetime64("2023-01-01")

    preparation = mapping(read_json((root / str(observation["path"])).parent / "preparation.json"))
    assert preparation["projection_rank"] == 81
    assert (
        float(str(preparation["projection_condition"])) * float(np.spacing(np.float32(1)))
        <= spec.settings.spatial.conditioning_relative_error_budget
    )

    if spec.mode == "monthly":

        assert len(result.sampling.dates) == 240
        assert np.any(np.diff(result.payload.observations.original.values, axis=0) != 0)

    return result, {
        "task_id": task_id,
        "product": record["product"],
        "mode": spec.mode,
        "geometry": wire(result.geometry),
        "normalization": wire(result.normalization),
        "projection_rank": preparation["projection_rank"],
        "projection_condition": preparation["projection_condition"],
        "coverage": record["coverage"],
        "result": str(path),
        "bytes": sum(item.stat().st_size for item in path.rglob("*") if item.is_file()),
    }


def completed_results(root: Path) -> dict[str, CompactRunResult]:
    """
    Publishes component measurements only after every frozen task verifies.
    """

    status = studies.study_status(root)
    assert status.state == "completed"
    results = {}
    reports = []

    for task in status.tasks:

        task_id = str(task["task_id"])
        result, report = verify_result(root, task_id)
        results[task_id] = result
        reports.append(report)

    atomic_json(root / "verification.json", {"tasks": reports, "measurements": status.measurements})
    return results


def compare_results(
    first: dict[str, CompactRunResult], second: dict[str, CompactRunResult]
) -> None:
    """
    Requires exact scientific arrays across fresh serial and bounded-parallel computations.
    """

    assert first.keys() == second.keys()

    for task_id, left in first.items():

        right = second[task_id]
        assert left.normalization == right.normalization

        for name in ("fields", "observations", "constraints", "masks", "diagnostics"):

            xr.testing.assert_identical(getattr(left.payload, name), getattr(right.payload, name))


def wait_running(process: subprocess.Popen[bytes], root: Path, previous: set[Path]) -> Path:
    """
    Waits only for a new owned worker and never identifies ownership from a stale PID.
    """

    deadline = time.monotonic() + 180

    while time.monotonic() < deadline and process.poll() is None:

        for path in set(root.glob("attempts/*/*/request.json")) - previous:

            if (path.parent / "events/000001.json").exists():

                return path

        time.sleep(0.02)

    raise AssertionError("Worker did not enter running; inspect the retained command log.")


def failure_attempt(config: Path, root: Path, log: Path, interrupt: bool) -> None:
    """
    Disrupts only a new owned attempt; real numerical adapters remain unchanged.
    """

    old = set(root.glob("attempts/*/*/request.json"))

    with log.open("w", encoding="utf-8") as stream:

        with subprocess.Popen(
            command("load_model_sweep.py", run_arguments(config, root, "serial")),
            cwd=WORKSPACE,
            env={**os.environ, **THREAD_ENVIRONMENT},
            stdout=stream,
            stderr=subprocess.STDOUT,
        ) as process:

            request_path = wait_running(process, root, old)
            pid = int(str(mapping(read_json(request_path))["pid"]))

            if interrupt:

                os.kill(pid, signal.SIGTERM)

            else:

                os.kill(pid, signal.SIGSTOP)

                try:

                    (request_path.parent / "result").write_bytes(b"Injected publication failure.")

                finally:

                    os.kill(pid, signal.SIGCONT)

            assert process.wait() != 0

    expected = "interrupted" if interrupt else "failed"
    events = [
        mapping(read_json(path)) for path in sorted(request_path.parent.glob("events/*.json"))
    ]
    assert events[-1]["state"] in (("running", "interrupted") if interrupt else (expected,))
    assert not list(root.glob("completions/*.json"))


def run_producers(root: Path, alna_root: Path, producer: Path) -> None:
    """
    Compares actual fresh serial and parallel ALNA certifications before consumption.
    """

    for backend in ("serial", "parallel"):

        arguments = [
            "run",
            "--config",
            str(producer),
            "--output-root",
            str(alna_root / backend),
            "--backend",
            backend,
            "--measure-resources",
        ]

        if backend == "parallel":

            arguments.extend(["--workers", "2"])

        invoke("alna_rheology_sweep.py", arguments, root / f"alna-{backend}.log")

    collection = studies.read_collection(alna_root / "serial/collection.json")
    other = studies.read_collection(alna_root / "parallel/collection.json")
    assert len(collection.targets) == 2
    assert [entry.response.model.sha256 for entry in collection.entries] == [
        entry.response.model.sha256 for entry in other.entries
    ]
    assert collection.targets[0].response.elastic
    assert np.all(
        load_response(collection.selection(collection.targets[0].task_id)).response.imag.values == 0
    )
    assert np.any(
        load_response(collection.selection(collection.targets[1].task_id)).response.imag.values != 0
    )

    for entry in collection.entries:

        task = mapping(read_json(alna_root / f"serial/tasks/{entry.task_id}.json"))
        assert mapping(task["integration"])["compute_tides"] is False
        assert mapping(task["integration"])["compute_partials"] is False

    before = {path: path.read_bytes() for path in (alna_root / "serial/completions").glob("*.json")}
    invoke(
        "alna_rheology_sweep.py",
        [
            "run",
            "--config",
            str(producer),
            "--output-root",
            str(alna_root / "serial"),
            "--measure-resources",
        ],
        root / "alna-retry.log",
    )
    assert all(path.read_bytes() == content for path, content in before.items())


def run_comparison(root: Path, full: Path, group: int) -> None:
    """
    Compares fresh matching local backends and verifies timing-preserving identical retry.
    """

    label = ("csr-gfz", "jpl-itsg-lia", "mssa")[group]
    config = selected_recipe(full, root / f"{label}.json", group=group)
    assert studies.plan_study(studies.read_recipe(config)).task_count == 2
    serial = root / f"{label}-serial"
    parallel = root / f"{label}-parallel"
    invoke(
        "load_model_sweep.py",
        run_arguments(config, serial, "serial"),
        root / f"{label}-serial.log",
    )
    invoke(
        "load_model_sweep.py",
        run_arguments(config, parallel, "parallel"),
        root / f"{label}-parallel.log",
    )
    compare_results(completed_results(serial), completed_results(parallel))
    before = {path: path.read_bytes() for path in serial.glob("completions/*.json")}
    measurements = studies.study_status(serial).measurements
    invoke(
        "load_model_sweep.py",
        run_arguments(config, serial, "serial"),
        root / f"{label}-retry.log",
    )
    assert studies.study_status(serial).measurements == measurements
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.mssa
def test_fresh_coupled_coarse_studies() -> None:
    """
    Runs and publishes a bounded actual-source route without claiming full Cartesian accuracy.
    """

    name = f"w6_coupled_20261112_{uuid4().hex[:10]}"
    root = output_directory("load_models", "scientific_tests") / name
    existing = os.environ.get("W6_ALNA_ROOT")
    alna_root = (
        Path(existing).resolve()
        if existing
        else output_directory("alna", "scientific_tests") / name
    )
    root.mkdir(parents=True, exist_ok=False)

    if not existing:

        alna_root.mkdir(parents=True, exist_ok=False)
    print(f"W6 deliverables: {root}; ALNA: {alna_root}", flush=True)
    identity = runtime_identity()
    producer = root / "alna-recipe.json"
    producer_recipe(
        producer,
        (
            str(mapping(mapping(read_json(alna_root / "serial/study.json"))["recipe"])["study"])
            if existing
            else name
        ),
    )

    run_producers(root, alna_root, producer)
    full = load_recipe(root, alna_root / "serial/collection.json")
    pilot = selected_recipe(full, root / "pilot.json", pilot=True)
    retry_root = root / "pilot-retry"
    failure_attempt(pilot, retry_root, root / "failed.log", interrupt=False)
    failure_attempt(pilot, retry_root, root / "interrupted.log", interrupt=True)
    arguments = run_arguments(pilot, retry_root, "serial")
    invoke("load_model_sweep.py", arguments, root / "pilot.log")
    completed_results(retry_root)

    events = [mapping(read_json(path)) for path in retry_root.glob("attempts/*/*/events/*.json")]
    assert {str(event["state"]) for event in events} == {
        "running",
        "failed",
        "interrupted",
        "completed",
    }

    for group in range(3):

        run_comparison(root, full, group)

    assert runtime_identity() == identity
    atomic_json(
        root / "acceptance.json",
        {
            "state": "completed",
            "inventory_count": 72,
            "executed_distinct_load_tasks": 6,
            "fresh_matching_backends": ["serial", "parallel"],
            "pilot": (
                "separate root repeats one mean/off task; " "failed/interrupted attempts retained"
            ),
            "batches": BATCHES,
            "runtime": identity,
            "limits": (
                "20-degree execution only; upstream pole models unreported; "
                "DDK7 M-SSA approximation; no cluster/native acceptance"
            ),
        },
    )
