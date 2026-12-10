"""
Freezes bounded named-study selections for immutable local and rendered-array execution.
"""

from dataclasses import asdict, fields
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from symbolic_base_models.execution import ExecutionRequest
from symbolic_base_models.frozen_execution import dispatch_workers, freeze_sources
from symbolic_base_models.frozen_runtime import source_files
from symbolic_base_models.indexed_records import IndexedRecord, write_records

from .collections import CompletionVerifier, object_record, reduce_collection, reference_from
from .model_io import read_verified_object
from .studies import (
    AlnaStudy,
    StudyStatus,
    finalize_study,
    run_selected_task,
    study_status,
    validate_study_execution,
)
from .study_records import canonical, digest, file_ref, owned_path, record, runtime_identity

__all__ = ["write_frozen_execution", "run_frozen_task", "run_study"]
REQUEST = TypeAdapter(ExecutionRequest)


def write_frozen_execution(
    study: AlnaStudy,
    request: ExecutionRequest,
    task_ids: tuple[str, ...],
    intermediates: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    """
    Pins one dependency phase without embedding a full study inventory in worker reads.
    """

    if request.dry_run or request.batches is not None:

        raise ValueError("ALNA frozen execution requires a real request without load batches.")

    if (
        not task_ids
        or len(set(task_ids)) != len(task_ids)
        or not set(task_ids) <= set(study.task_ids)
    ):

        raise ValueError("Frozen task selection must contain distinct study tasks.")

    if not set(intermediates) <= set(task_ids):

        raise ValueError("Diagnostic selection must belong to this execution phase.")

    workspace = Path(__file__).resolve().parents[2]
    roots = {name: workspace / name for name in ("symbolic_base_models", "alna")}
    bundle = freeze_sources(
        study.root / "attempts" / "runtimes",
        roots,
        {name: root / name for name, root in roots.items()},
        ("alna", "symbolic_base_models", "numpy", "scipy", "sympy", "pydantic", "pandas"),
    )
    directory = study.root / "attempts" / "executions" / str(uuid4())
    metadata = {
        "schema": "alna.execution/v2",
        "entrypoint": "alna.frozen_studies:run_frozen_task",
        "bundle_sha256": bundle.stem.removeprefix("runtime-"),
        "root": str(study.root.resolve()),
        "execution_directory": str(directory.resolve()),
        "recipe_sha256": study.recipe_sha256,
        "runtime_sha256": digest(runtime_identity()),
        "request": {"schema": "study.execution/v1", **asdict(request)},
    }
    rows = [
        {
            "task_id": task_id,
            "task_record": asdict(
                file_ref(study.root / "tasks" / f"{task_id}.json", study.root, "task")
            ),
            **({"save_intermediates": True} if task_id in intermediates else {}),
        }
        for task_id in task_ids
    ]
    return bundle, write_records(directory, metadata, rows)


def run_frozen_task(selected: IndexedRecord) -> None:
    """
    Validates one authenticated task and enters the normal ownership/attempt lifecycle.
    """

    metadata = record(selected.metadata)
    row = record(selected.payload)
    expected = {
        "schema",
        "entrypoint",
        "bundle_sha256",
        "root",
        "execution_directory",
        "recipe_sha256",
        "runtime_sha256",
        "request",
    }

    if (
        set(metadata) != expected
        or metadata["schema"] != "alna.execution/v2"
        or metadata["entrypoint"] != "alna.frozen_studies:run_frozen_task"
        or source_files(Path(__file__).parent, recursive=False) is None
        or metadata["runtime_sha256"] != digest(runtime_identity())
    ):

        raise ValueError("Invalid frozen ALNA runtime or descriptor binding.")

    root_value = metadata["root"]
    execution_directory = metadata["execution_directory"]

    if not isinstance(root_value, str) or not isinstance(execution_directory, str):

        raise ValueError("Invalid frozen ALNA execution paths.")

    root = Path(root_value)
    directory = Path(execution_directory)

    if (
        not root.is_absolute()
        or str(root.resolve()) != root_value
        or directory.parent != root / "attempts" / "executions"
    ):

        raise ValueError("Frozen ALNA execution is outside its bound study root.")

    task_id = row.get("task_id")
    keys = {"task_id", "task_record"} | (
        {"save_intermediates"} if "save_intermediates" in row else set()
    )

    if (
        set(row) != keys
        or not isinstance(task_id, str)
        or row.get("save_intermediates", True) is not True
    ):

        raise ValueError("Invalid frozen ALNA task selection.")

    reference = reference_from(row["task_record"])

    if owned_path(root, reference.path) != owned_path(root, f"tasks/{task_id}.json"):

        raise ValueError("Frozen task record path disagrees with selected task.")

    task = read_verified_object(reference, root)

    if (
        task.get("schema") != "alna.study.task/v1"
        or task.get("task_id") != task_id
        or task.get("recipe_sha256") != metadata["recipe_sha256"]
    ):

        raise ValueError("Frozen task does not belong to its bound recipe.")

    request = metadata["request"]

    if (
        not isinstance(request, dict)
        or request.get("schema") != "study.execution/v1"
        or set(request) != {"schema", *(field.name for field in fields(ExecutionRequest))}
    ):

        raise ValueError("Invalid frozen ALNA execution request.")

    validated = REQUEST.validate_json(
        canonical({key: value for key, value in request.items() if key != "schema"}), strict=True
    )

    if validated.dry_run or validated.batches is not None:

        raise ValueError("ALNA worker cannot execute this request.")

    manifest = {"runtime_identity": runtime_identity(), "request": request, "selection": [row]}
    run_selected_task(
        root, directory / f"header-{selected.header_sha256}.json", selected.index, task, manifest
    )


def run_study(
    study: AlnaStudy,
    request: ExecutionRequest,
    intermediates: tuple[str, ...] = (),
) -> "StudyStatus":
    """
    Dispatches dependency phases with identical immutable commands for all submission modes.
    """

    validate_study_execution(study, request, intermediates)
    verification = CompletionVerifier(study.root)
    status = study_status(study.root, verification=verification)
    pending = {str(row["task_id"]) for row in status.tasks if row["state"] != "completed"}

    if not pending:

        if not request.dry_run:

            reduce_collection(study.root, verification=verification)

        return status

    prerequisite: str | None = None

    for kind in ("reference", "rheology"):

        task_ids = tuple(
            task_id
            for task_id in study.task_ids
            if task_id in pending
            and object_record(study.root / "tasks" / f"{task_id}.json")["kind"] == kind
        )

        if not task_ids:

            continue

        if request.dry_run:

            bundle = study.root / "attempts" / "runtimes" / f"runtime-{'0' * 64}.zip"
            header = study.root / "attempts" / "executions" / f"header-{'0' * 64}.json"

        else:

            bundle, header = write_frozen_execution(
                study, request, task_ids, tuple(task for task in intermediates if task in task_ids)
            )

        submission = dispatch_workers(
            bundle, header, len(task_ids), request, study.root / "logs", afterok=prerequisite
        )

        if submission is not None:

            prerequisite = submission.job_id

    if request.dry_run or (request.backend == "slurm" and not request.wait):

        return status

    return finalize_study(study.root)
