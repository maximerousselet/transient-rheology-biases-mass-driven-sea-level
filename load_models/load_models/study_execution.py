"""
Owns certified load-study attempts and verifies saved completion evidence.
"""

import os
import platform
from pathlib import Path
from uuid import uuid4

from symbolic_base_models import execution

from . import certified_execution, jobs
from .certified_execution import ocean_mean_exports
from .contracts import CompactRunSpec, RunSpec
from .products import payload_digest, read_result
from .study_attempts import event
from .study_records import (
    FileRef,
    Json,
    StudyStatus,
    atomic_json,
    decode,
    digest,
    exact,
    file_ref,
    identity,
    mapping,
    now,
    owned_path,
    read_json,
    strings,
    study_lock,
    wire,
)
from .verification import verification_scope
from .worker_inputs import VerifiedWorkerInputs

__all__ = [
    "study_record",
    "ocean_mean_exports",
    "task_spec",
    "verify_completion",
    "event",
    "attempt_state",
    "task_attempts",
    "study_status",
    "study_progress",
    "execution_request",
    "run_bound_task",
    "request_record",
]


def task_spec(root: Path, task_id: str) -> RunSpec:
    """
    Revalidates a task's bound manifest and selects by frozen ID, never sorted index.
    """

    task = exact(
        read_json(owned_path(root, f"tasks/{task_id}.json")),
        "schema task_id recipe_sha256 collection_sha256 target_id elastic_reference_id product "
        "mode lia frederikse_requested frederikse_canonical coverage prepared_sources manifest "
        "manifest_task_id scientific_identity",
        "load.study.task/v1",
    )

    if task["task_id"] != task_id or task["recipe_sha256"] != study_record(root)["recipe_sha256"]:

        raise ValueError("Task record does not belong to the frozen study.")
    reference = decode(FileRef, task["manifest"])
    path = reference.source(root, owned=True).path
    tasks = jobs.read_manifest(path.parent)
    selected = [spec for spec in tasks if spec.task_id == task["manifest_task_id"]]

    if len(selected) != 1 or payload_digest(selected[0]) != task["scientific_identity"]:

        raise ValueError("Task manifest mapping or scientific identity mismatch.")

    return selected[0]


def verify_completion(root: Path, task_id: str, *, deep: bool = True) -> Path:
    """
    Verifies both immutable attempt evidence and the complete compact product.
    """

    if (
        mapping(read_json(owned_path(root, f"completions/{task_id}.json"))).get("schema")
        == certified_execution.COMPLETION
    ):

        return certified_execution.verify_completion(root, task_id, deep=deep)

    completion_path = owned_path(root, f"completions/{task_id}.json")
    completion = exact(read_json(completion_path), "task_id attempt_id result scientific_identity")
    attempt = completion["attempt_id"]
    result = completion["result"]

    if (
        completion["task_id"] != task_id
        or not isinstance(attempt, str)
        or not isinstance(result, str)
    ):

        raise ValueError("Malformed completion task/attempt/result association.")

    attempt_root = owned_path(root, f"attempts/{task_id}/{attempt}")

    if completion_path.read_bytes() != (attempt_root / "completion.json").read_bytes():

        raise ValueError("Winning completion differs from immutable attempt evidence.")

    path = owned_path(root, result)

    if not path.is_relative_to(attempt_root / "result"):

        raise ValueError("Completed product is outside its owning attempt.")

    spec = task_spec(root, task_id)

    if completion["scientific_identity"] != payload_digest(spec):

        raise ValueError("Completed scientific identity differs from frozen task.")

    if ocean_mean_exports(root):

        read_result(path, expected=CompactRunSpec(spec), ocean_mean_trends_only=True)

    else:

        read_result(path, expected=CompactRunSpec(spec))
    return path


def attempt_state(attempt: Path) -> str:
    """
    Reads terminal or running evidence without reclaiming a live owner.
    """

    events = sorted((attempt / "events").glob("*.json"))
    return str(mapping(read_json(events[-1]))["state"]) if events else "prepared"


def task_attempts(root: Path, task_id: str) -> tuple[Path, ...]:
    """
    Orders owned attempts by their recorded start timestamp rather than directory age.
    """

    paths = (root / "attempts" / task_id).glob("*/request.json")
    return tuple(
        sorted(
            (path.parent for path in paths),
            key=lambda path: str(mapping(read_json(path / "request.json"))["started_at"]),
        )
    )


@verification_scope()
def study_status(root: Path, *, deep: bool = True) -> StudyStatus:
    """
    Reads and verifies the complete frozen inventory without calculations or implicit repair.
    """

    study = study_record(root)
    tasks: list[dict[str, Json]] = []
    completions = []
    measurements: dict[str, Json] = {}

    for task_id in strings(study["requested_task_ids"]):

        if deep:

            task_spec(root, task_id)

        attempts = task_attempts(root, task_id)
        attempt = attempts[-1] if attempts else None
        state = attempt_state(attempt) if attempt is not None else "prepared"
        path = owned_path(root, f"completions/{task_id}.json")

        if path.exists():

            verify_completion(root, task_id, deep=deep)
            state = "completed"
            completions.append(file_ref(path, root, "completion"))

        tasks.append(
            {
                "task_id": task_id,
                "state": state,
                "attempt_id": attempt.name if attempt is not None else None,
            }
        )
        measurements[task_id] = [
            {
                "attempt_id": previous.name,
                "values": read_json(previous / "measurements.json"),
            }
            for previous in attempts
            if (previous / "measurements.json").exists()
        ]

    states = {str(task["state"]) for task in tasks}
    state = next(
        (value for value in ("running", "failed", "interrupted", "prepared") if value in states),
        "completed",
    )
    return StudyStatus(
        schema="study.status/v1",
        recipe_sha256=str(study["recipe_sha256"]),
        state=state,
        tasks=tuple(tasks),
        pending_errors=(),
        completion_paths=tuple(completions),
        measurements=measurements,
    )


def study_progress(root: Path) -> dict[str, Json]:
    """
    Reports operational markers only without decoding payloads or opening original sources.
    """

    study = study_record(root)
    rows: list[Json] = []

    for task_id in strings(study["requested_task_ids"]):

        path = owned_path(root, f"completions/{task_id}.json")
        completed = path.exists()

        if completed:

            marker = mapping(read_json(path))

            if marker.get("task_id") != task_id or not isinstance(marker.get("attempt_id"), str):

                raise ValueError("Invalid operational completion task/attempt association.")

        rows.append({"task_id": task_id, "state": "reported_completed" if completed else "pending"})

    return {
        "schema": "load.study.progress/v1",
        "recipe_sha256": study["recipe_sha256"],
        "assurance": "operational markers only; scientific content has not been verified",
        "tasks": rows,
    }


def execution_request(value: Json) -> execution.ExecutionRequest:
    """
    Restores named batch widths for the shared exact execution decoder.
    """

    return execution.ExecutionRequest.from_record(mapping(value), load=True)


def run_bound_task(
    root: Path,
    execution_manifest: Path,
    task_index: int,
    task_id: str,
    spec: RunSpec,
    request: execution.ExecutionRequest,
    selected: dict[str, Json],
    verified: VerifiedWorkerInputs,
) -> Path:
    """
    Owns one certificate-bound indexed task for its full attempt lifetime.
    """

    with study_lock(root, task_id):

        if (root / "completions" / f"{task_id}.json").exists():

            return certified_execution.verify_completion(
                root, task_id, spec, deep=False, certificate_sha256=verified.certificate_sha256
            )

        for previous in task_attempts(root, task_id):

            if attempt_state(previous) == "running":

                event(
                    previous,
                    "interrupted",
                    "Previous owner released its lifetime kernel lock.",
                )

        attempt_id = str(uuid4())
        attempt = owned_path(root, f"attempts/{task_id}/{attempt_id}")
        atomic_json(
            attempt / "request.json",
            {
                "execution_manifest": str(execution_manifest.resolve()),
                "task_index": task_index,
                "started_at": now(),
                "host": platform.node(),
                "pid": os.getpid(),
                "owner_uuid": attempt_id,
                "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
            },
        )

        return certified_execution.compute_attempt(root, verified, request, attempt, selected)


def request_record(request: execution.ExecutionRequest) -> dict[str, Json]:
    """
    Writes named batch controls in the exact shared execution/v1 wire schema.
    """

    result = wire(request)
    result["schema"] = "study.execution/v1"
    result["batches"] = (
        None
        if request.batches is None
        else dict(
            zip(
                ("harmonic_width", "frequency_width", "time_width"),
                request.batches,
                strict=True,
            )
        )
    )
    return result


def study_record(root: Path) -> dict[str, Json]:
    """
    Rejects malformed or changed study metadata before status inspection or execution.
    """

    record = exact(
        read_json(root / "study.json"),
        "schema recipe recipe_sha256 requested_task_ids scheduler_logs",
        "study.record/v1",
    )

    if digest(identity(record["recipe"])) != record["recipe_sha256"]:

        raise ValueError("Study recipe identity mismatch.")

    strings(record["requested_task_ids"])
    return record
