"""
Freezes task manifests and launches the same serial worker locally or through SLURM.
"""

import math
import os
import shutil
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal, overload

import numpy as np
import xarray as xr

from symbolic_base_models import execution

from .compact import geometry_from_axis
from .contracts import (
    BatchPolicy,
    CompactRunResult,
    CompactRunSpec,
    HarmonicConvention,
    LoadMode,
    NormalizationReport,
    OceanMeanTrendResult,
    ReconstructionSettings,
    RunInputs,
    RunSpec,
)
from .history_time import build_time_axis
from .inputs import load_inputs
from .leakage import load_ddk_kernel
from .local_execution import run_commands
from .locking import kernel_lock
from .pipeline import NormalizationFailure, run_compact_pipeline
from .products import (
    payload_digest,
    read_payload,
    read_result,
    result_directory,
    runtime_identity,
    verify_spec,
    write_payload,
    write_result,
)
from .response_io import load_response
from .response_products import ResponsePreparation, read_prepared_response
from .responses import PreparedResponse
from .study_records import atomic_json
from .worker_inputs import VerifiedWorkerInputs

THREAD_ENVIRONMENT = execution.numerical_thread_environment()

__all__ = [
    "expand_tasks",
    "write_manifest",
    "read_manifest",
    "execute_pipeline",
    "execute_verified_pipeline",
    "run_worker",
    "write_normalization_report",
    "workspace_python",
    "worker_command",
    "run_local",
    "build_slurm_script",
    "submit_slurm",
    "THREAD_ENVIRONMENT",
    "SlurmResources",
    "build_task_selections",
    "verify_outputs",
]


@dataclass(frozen=True)
class SlurmResources:
    """
    Carries optional scheduler resources without changing numerical worker selection.
    """

    account: str | None = None
    partition: str | None = None
    walltime: str = "01:00:00"
    memory: str = "4G"
    cpus_per_task: int = 1
    python_module: str | None = None


def build_task_selections(
    inputs: tuple[RunInputs, ...],
    modes: tuple[LoadMode, ...],
    settings: tuple[ReconstructionSettings, ...],
    convention: HarmonicConvention,
) -> tuple[RunSpec, ...]:
    """
    Expands explicit model/input and load-assumption products into stable content-derived IDs.
    """

    selections = []

    for selected, mode, policy in product(inputs, modes, settings):

        spec = RunSpec("selection", mode, selected, convention, policy)
        selections.append(replace(spec, task_id=f"{mode}-{payload_digest(spec)}"))

    return expand_tasks(tuple(selections))


def expand_tasks(selections: tuple[RunSpec, ...]) -> tuple[RunSpec, ...]:
    """
    Deduplicates exact scientific selections and rejects task-name collisions in stable order.
    """

    identities: dict[str, str] = {}
    unique: dict[str, RunSpec] = {}

    for spec in selections:

        identity = payload_digest(replace(spec, task_id="identity"))

        if spec.task_id in identities and identities[spec.task_id] != identity:

            raise ValueError(f"Conflicting task ID: {spec.task_id}.")

        identities[spec.task_id] = identity
        unique.setdefault(identity, spec)

    if not unique:

        raise ValueError("A task manifest cannot be empty.")

    return tuple(sorted(unique.values(), key=lambda spec: spec.task_id))


def write_manifest(selections: tuple[RunSpec, ...], directory: Path) -> Path:
    """
    Freezes explicitly selected tasks once; never discovers models during worker execution.
    """

    tasks = expand_tasks(selections)

    for spec in tasks:

        verify_spec(spec)

    directory.parent.mkdir(parents=True, exist_ok=True)

    if directory.exists():

        raise FileExistsError(f"Manifest directory already exists: {directory}.")

    temporary = Path(mkdtemp(prefix=".manifest-", dir=directory.parent))

    try:

        write_payload((runtime_identity(), tasks), temporary)
        temporary.rename(directory)

    finally:

        if temporary.exists():

            shutil.rmtree(temporary)

    return directory


def read_manifest(directory: Path) -> tuple[RunSpec, ...]:
    """
    Rejects stale runtime identities, changed inputs and damaged manifest sidecars.
    """

    value = read_payload(directory)

    if not isinstance(value, tuple) or len(value) != 2 or value[0] != runtime_identity():

        raise ValueError("Frozen task manifest runtime does not match this worker.")

    tasks = value[1]

    if not isinstance(tasks, tuple) or not all(isinstance(spec, RunSpec) for spec in tasks):

        raise ValueError("Frozen task manifest requires RunSpec selections.")

    result = tuple(spec for spec in tasks if isinstance(spec, RunSpec))

    if len(expand_tasks(result)) != len(result):

        raise ValueError("Frozen task manifest contains duplicate selections.")

    for spec in result:

        verify_spec(spec)

    return result


@overload
def execute_pipeline(
    spec: RunSpec,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    response_root: Path | None = None,
    *,
    ocean_mean_trends_only: Literal[False] = False,
) -> CompactRunResult: ...


@overload
def execute_pipeline(
    spec: RunSpec,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    response_root: Path | None = None,
    *,
    ocean_mean_trends_only: Literal[True],
) -> OceanMeanTrendResult: ...


def execute_pipeline(
    spec: RunSpec,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    response_root: Path | None = None,
    *,
    ocean_mean_trends_only: bool = False,
) -> CompactRunResult | OceanMeanTrendResult:
    """
    Loads pinned sources and reusable FFT responses before the batched numerical pipeline.
    """

    inputs, unused_provenance = load_inputs(spec)
    response = load_worker_response(spec, inputs, response_root)
    sources = [source for source in spec.inputs.sources if source.role == "ddk_kernel"]

    if len(sources) != 1:

        raise ValueError("A worker requires one frozen ddk_kernel source.")

    kernel = load_ddk_kernel(
        sources[0],
        7 if inputs.attrs.get("contemporary_product") == "filled_mssa" else 5,
    )

    if ocean_mean_trends_only:

        historical: dict[str, np.ndarray] = {}
        return run_compact_pipeline(
            spec, inputs, response, kernel, batches, intermediates, historical
        )

    return run_compact_pipeline(spec, inputs, response, kernel, batches, intermediates)


def execute_verified_pipeline(
    verified: VerifiedWorkerInputs,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    *,
    ocean_mean_trends_only: bool = False,
) -> CompactRunResult | OceanMeanTrendResult:
    """
    Executes resident certified numerical inputs without reopening scientific source files.
    """

    if verified.runtime != runtime_identity():

        raise ValueError("Consumed input runtime differs from this worker.")

    if ocean_mean_trends_only:

        if verified.spec.mode != "trend" or intermediates is not None:

            raise ValueError("Scalar verified execution requires trend mode without diagnostics.")

        historical: dict[str, np.ndarray] = {}
        return run_compact_pipeline(
            verified.spec,
            verified.inputs,
            verified.response,
            verified.kernel,
            batches,
            None,
            historical,
        )

    return run_compact_pipeline(
        verified.spec, verified.inputs, verified.response, verified.kernel, batches, intermediates
    )


def load_worker_response(
    spec: RunSpec, inputs: xr.Dataset, root: Path | None
) -> xr.Dataset | PreparedResponse:
    """
    Loads pinned prepared responses or shares one immutable preparation across legacy workers.
    """

    prepared = [source for source in spec.inputs.sources if source.role == "prepared_response"]

    if len(prepared) > 1:

        raise ValueError("A worker accepts exactly one prepared response input.")

    if prepared:

        return read_prepared_response(prepared[0], spec.inputs.response)

    if root is None:

        return load_response(spec.inputs.response, compact=True)

    geometry = geometry_from_axis(build_time_axis(spec.settings.time, inputs.observation))
    source = ResponsePreparation(root).prepare(
        spec.inputs.response, geometry, spec.settings.spatial.harmonic_limit
    )
    return read_prepared_response(source, spec.inputs.response)


def run_worker(
    spec: RunSpec,
    run_root: Path,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    *,
    ocean_mean_trends_only: bool = False,
) -> Path:
    """
    Executes one serial task or resumes only a completely verified matching result.
    """

    if ocean_mean_trends_only and (spec.mode != "trend" or intermediates is not None):

        raise ValueError(
            "Ocean trend summaries require trend mode without diagnostic intermediates."
        )

    verify_spec(spec)
    compact_spec = CompactRunSpec(spec)
    destination = result_directory(compact_spec, run_root)

    if destination.exists():

        read_result(
            destination,
            expected=compact_spec,
            ocean_mean_trends_only=ocean_mean_trends_only,
        )
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)

    with kernel_lock(destination.with_name(destination.name + ".worker.lock")):

        if destination.exists():

            read_result(
                destination,
                expected=compact_spec,
                ocean_mean_trends_only=ocean_mean_trends_only,
            )
            return destination

        report_path = destination.with_name(destination.name + ".normalization.json")
        initial_runtime = runtime_identity()

        try:

            if ocean_mean_trends_only:

                result = execute_pipeline(
                    spec,
                    batches,
                    response_root=run_root / "prepared_responses",
                    ocean_mean_trends_only=True,
                )

            else:

                result = (
                    execute_pipeline(spec, batches, response_root=run_root / "prepared_responses")
                    if intermediates is None
                    else execute_pipeline(
                        spec, batches, intermediates, run_root / "prepared_responses"
                    )
                )

        except NormalizationFailure as error:

            write_normalization_report(error.report, report_path)
            raise

        write_normalization_report(result.normalization, report_path)

        if runtime_identity() != initial_runtime:

            raise ValueError("Runtime implementation changed during worker execution.")

        if payload_digest(result.spec) != payload_digest(compact_spec):

            raise ValueError("Pipeline returned a result for a different selection.")

        return write_result(result, run_root)


def write_normalization_report(report: NormalizationReport, path: Path) -> None:
    """
    Retains final measured trends and trial evidence even when no product can be published.
    """

    record = asdict(report)
    record["target_mm_per_year"] = (
        report.target_mm_per_year if math.isfinite(report.target_mm_per_year) else None
    )
    record["steps"] = [
        {
            key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in asdict(step).items()
        }
        for step in report.steps
    ]
    measured = report.steps[-1].processed_trend_mm_per_year if report.steps else float("nan")
    record["final_measured_trend_mm_per_year"] = measured if math.isfinite(measured) else None
    atomic_json(path, record, replace=True)


def workspace_python() -> Path:
    """
    Selects the existing workspace interpreter without falling back to another environment.
    """

    return execution.workspace_python(Path(__file__).resolve().parents[2])


def worker_command(
    manifest: Path, run_root: Path, index: int, batches: BatchPolicy = BatchPolicy()
) -> list[str]:
    """
    Builds the identical one-based manifest selection used by local and SLURM execution.
    """

    return [
        str(workspace_python()),
        "-m",
        "load_models.cli",
        "worker",
        "--manifest",
        str(manifest.resolve()),
        "--run-root",
        str(run_root.resolve()),
        "--harmonic-width",
        str(batches.harmonic_width),
        "--frequency-width",
        str(batches.frequency_width),
        "--time-width",
        str(batches.time_width),
        "--index",
        str(index),
    ]


def run_local(
    manifest: Path,
    run_root: Path,
    max_running: int = 1,
    batches: BatchPolicy = BatchPolicy(),
) -> tuple[Path, ...]:
    """
    Runs separate workers with configured numerical threads and bounded task concurrency.
    """

    tasks = read_manifest(manifest)

    if max_running < 1:

        raise ValueError("Local concurrency must be positive.")

    statuses = run_commands(
        (worker_command(manifest, run_root, index, batches) for index in range(1, len(tasks) + 1)),
        max_running,
        {**os.environ, **execution.numerical_thread_environment()},
    )

    if any(status != 0 for status in statuses):

        raise RuntimeError(f"Local worker failures by task: {statuses}.")

    return verify_outputs(tasks, run_root)


def verify_outputs(tasks: tuple[RunSpec, ...], run_root: Path) -> tuple[Path, ...]:
    """
    Requires every requested task to survive a full verified reload.
    """

    paths = tuple(result_directory(CompactRunSpec(spec), run_root) for spec in tasks)

    for spec, path in zip(tasks, paths, strict=True):

        read_result(path, expected=CompactRunSpec(spec))

    return paths


def build_slurm_script(
    manifest: Path,
    run_root: Path,
    batches: BatchPolicy = BatchPolicy(),
    resources: SlurmResources = SlurmResources(),
) -> str:
    """
    Resolves the workspace from installed source, independently of submission directory.
    """

    command = worker_command(manifest, run_root, 1, batches)
    return execution.render_array(
        execution.ExecutionContext(
            Path(__file__).resolve().parents[2],
            Path(__file__).resolve().parents[2],
            run_root.resolve() / "logs",
            resources.python_module,
            "load_models_array",
        ),
        tuple(command),
        len(command) - 1,
        array_resources(resources, 1),
    )


def array_resources(resources: SlurmResources, max_running: int) -> execution.ArrayResources:
    """
    Retains optional legacy account selection at the shared scheduler boundary.
    """

    return execution.ArrayResources(
        resources.account or "",
        resources.partition,
        resources.walltime,
        resources.memory,
        resources.cpus_per_task,
        max_running,
    )


def submit_slurm(
    manifest: Path,
    run_root: Path,
    max_running: int = 1,
    wait: bool = False,
    dry_run: bool = False,
    resources: SlurmResources = SlurmResources(),
    batches: BatchPolicy = BatchPolicy(),
    export_script: Path | None = None,
) -> str:
    """
    Sends an isolated script through sbatch stdin; wait additionally verifies every product.
    """

    tasks = read_manifest(manifest)
    selected_resources = array_resources(resources, max_running)
    script = build_slurm_script(manifest, run_root, batches, resources)

    if export_script is not None:

        export_script.parent.mkdir(parents=True, exist_ok=True)
        export_script.write_text(script, encoding="utf-8")

    if dry_run:

        return f"--array=1-{len(tasks)}%{max_running}\n" + script

    (run_root.resolve() / "logs").mkdir(parents=True, exist_ok=True)
    completed = execution.submit_array(script, len(tasks), selected_resources, wait)

    if wait:

        verify_outputs(tasks, run_root)

    return completed.stdout.strip()
