"""
Runs certified study selections through one immutable command on every submission backend.
"""

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from symbolic_base_models.execution import ExecutionRequest
from symbolic_base_models.frozen_execution import dispatch_workers, freeze_sources
from symbolic_base_models.frozen_runtime import source_files
from symbolic_base_models.indexed_records import IndexedRecord, write_records

from . import study_execution
from .certified_execution import decode_spec, unchecked_source
from .consumption import read_verified_bytes
from .contracts import RunSpec
from .execution_spec import encode_spec
from .products import RUNTIME_DISTRIBUTIONS, payload_digest, runtime_identity
from .study_records import (
    FileRef,
    Json,
    LoadStudy,
    decode,
    exact,
    file_ref,
    json_value,
    mapping,
    owned_path,
    wire,
)
from .verification import verification_scope
from .worker_inputs import load_verified_inputs, prepare_worker_inputs, provenance_record

__all__ = ["write_frozen_execution", "run_frozen_task", "run_studies"]
SCHEMA = "load.execution/v2"


@verification_scope()
def write_frozen_execution(
    studies: tuple[LoadStudy, ...],
    request: ExecutionRequest,
    selections: tuple[tuple[str, ...], ...],
    intermediates: tuple[str, ...] = (),
) -> tuple[Path, Path, int]:
    """
    Freezes all selected studies into one indexed inventory with a single concurrency policy.
    """

    if request.dry_run or request.batches is None or len(studies) != len(selections):

        raise ValueError("Frozen load execution requires real requests and explicit batch widths.")

    rows: list[dict[str, object]] = []

    for study, task_ids in zip(studies, selections, strict=True):

        if len(set(task_ids)) != len(task_ids) or not set(task_ids) <= set(study.task_ids):

            raise ValueError("Execution selection is outside its study inventory.")

        for task_id in task_ids:

            spec = study_execution.task_spec(study.root, task_id)
            certificate = prepare_worker_inputs(
                spec,
                study.root / "prepared_worker_inputs",
                shared_root=studies[0].root.parent / "prepared_numerical_inputs",
            )
            rows.append(
                {
                    "root": str(study.root.resolve()),
                    "recipe_sha256": study.recipe_sha256,
                    "task_id": task_id,
                    "spec": encode_spec(spec),
                    "task_record": wire(
                        file_ref(study.root / "tasks" / f"{task_id}.json", study.root, "task")
                    ),
                    "certificate": provenance_record(certificate),
                    "save_intermediates": task_id in intermediates,
                    "ocean_mean_trends_only": study_execution.ocean_mean_exports(study.root),
                }
            )

    if not rows:

        raise ValueError("Frozen execution requires at least one selected task.")

    roots = {
        name: Path(__file__).resolve().parents[2] / name
        for name in ("symbolic_base_models", "alna", "load_models", "pygfotoolbox")
    }
    packages = {name: root / name for name, root in roots.items() if name != "pygfotoolbox"}
    packages["pyGFOToolbox"] = roots["pygfotoolbox"] / "pyGFOToolbox"
    directory = studies[0].root / "attempts" / "executions" / str(uuid4())
    bundle = freeze_sources(
        studies[0].root / "attempts" / "runtimes",
        roots,
        packages,
        (*RUNTIME_DISTRIBUTIONS, "sympy", "pydantic"),
    )
    metadata = {
        "schema": SCHEMA,
        "entrypoint": "load_models.frozen_studies:run_frozen_task",
        "bundle_sha256": bundle.stem.removeprefix("runtime-"),
        "runtime_sha256": payload_digest(runtime_identity()),
        "request": study_execution.request_record(request),
    }
    return bundle, write_records(directory, metadata, rows), len(rows)


def selected_task(
    selected: IndexedRecord,
) -> tuple[Path, RunSpec, ExecutionRequest, dict[str, Json]]:
    """
    Validates one task/recipe/runtime/export binding without reading a study-wide inventory.
    """

    metadata = exact(
        json_value(selected.metadata),
        "schema entrypoint bundle_sha256 runtime_sha256 request",
        SCHEMA,
    )
    row = exact(
        json_value(selected.payload),
        "root recipe_sha256 task_id spec task_record certificate "
        "save_intermediates ocean_mean_trends_only",
    )

    if (
        metadata["entrypoint"] != "load_models.frozen_studies:run_frozen_task"
        or source_files(Path(__file__).parent) is None
        or metadata["runtime_sha256"] != payload_digest(runtime_identity())
    ):

        raise ValueError("Execution descriptor does not match the immutable runtime.")

    root_value = row["root"]

    if not isinstance(root_value, str) or not Path(root_value).is_absolute():

        raise ValueError("Execution study root must be absolute.")

    root = Path(root_value)

    if str(root.resolve()) != root_value:

        raise ValueError("Execution root must retain its canonical nonsymlink location.")

    spec = decode_spec(row["spec"])
    reference = decode(FileRef, row["task_record"])

    if owned_path(root, reference.path) != owned_path(root, f"tasks/{spec.task_id}.json"):

        raise ValueError("Execution task record is outside its bound task.")

    task = mapping(
        json_value(
            json.loads(
                read_verified_bytes(
                    replace(
                        reference, path=str(owned_path(root, reference.path))
                    ).unverified_source()
                )
            )
        )
    )

    if (
        task["task_id"] != row["task_id"]
        or spec.task_id != row["task_id"]
        or task["recipe_sha256"] != row["recipe_sha256"]
        or task["scientific_identity"] != payload_digest(spec)
    ):

        raise ValueError("Execution scientific task/recipe association differs.")

    if not isinstance(row["save_intermediates"], bool) or not isinstance(
        row["ocean_mean_trends_only"], bool
    ):

        raise ValueError("Execution policies must be Boolean.")

    if row["ocean_mean_trends_only"] != study_execution.ocean_mean_exports(root) or (
        row["save_intermediates"] and row["ocean_mean_trends_only"]
    ):

        raise ValueError("Execution export policy differs from its study.")

    request = study_execution.execution_request(metadata["request"])

    if request.dry_run or request.batches is None:

        raise ValueError("Execution worker needs real explicit batch widths.")

    return root, spec, request, row


def run_frozen_task(selected: IndexedRecord) -> None:
    """
    Enters the shared lifetime ownership path with one consumed numerical certificate.
    """

    root, spec, request, row = selected_task(selected)
    verified = load_verified_inputs(spec, unchecked_source(row["certificate"]))
    study_execution.run_bound_task(
        root,
        Path(f"header-{selected.header_sha256}.json"),
        selected.index,
        spec.task_id,
        spec,
        request,
        row,
        verified,
    )


def run_studies(
    studies: tuple[LoadStudy, ...],
    request: ExecutionRequest,
    intermediates: tuple[str, ...] = (),
) -> tuple[study_execution.StudyStatus, ...]:
    """
    Executes a combined certified selection through the common serial/local/SLURM dispatcher.
    """

    if not studies:

        return ()

    reports = tuple(study_execution.study_progress(study.root) for study in studies)
    selections = tuple(
        tuple(
            str(row["task_id"])
            for row in report["tasks"]
            if isinstance(row, dict) and row["state"] != "reported_completed"
        )
        for report in reports
        if isinstance(report["tasks"], list)
    )

    if not any(selections):

        return tuple(study_execution.study_status(study.root, deep=False) for study in studies)

    if request.dry_run:

        bundle = studies[0].root / "attempts" / "runtimes" / f"runtime-{'0' * 64}.zip"
        header = studies[0].root / "attempts" / "executions" / f"header-{'0' * 64}.json"
        count = sum(map(len, selections))

    else:

        bundle, header, count = write_frozen_execution(studies, request, selections, intermediates)
    dispatch_workers(bundle, header, count, request, studies[0].root / "logs")

    if request.dry_run or (request.backend == "slurm" and not request.wait):

        return tuple(
            study_execution.StudyStatus(
                "load.dispatch-progress/v1",
                study.recipe_sha256,
                "pending",
                (),
                (),
                (),
                {"assurance": "operational dispatch only"},
            )
            for study in studies
        )

    result = tuple(study_execution.study_status(study.root, deep=False) for study in studies)

    if any(status.state != "completed" for status in result):

        raise RuntimeError(
            "Execution ended without certified completion of the selected inventory."
        )

    return result
