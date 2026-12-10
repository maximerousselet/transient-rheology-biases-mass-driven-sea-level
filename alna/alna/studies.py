"""
Prepares and executes restartable named Love-number-only ALNA studies.
"""

import os
import platform
import resource
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np

from symbolic_base_models import validate_output_directory
from symbolic_base_models.execution import ExecutionRequest

from .collections import (
    FRAME,
    CompletionVerifier,
    model_assumptions,
    object_record,
    prepared_inputs,
    reduce_collection,
    reference_from,
    verification_operation,
    verify_numerical_model,
)
from .intermediates import save_modulus_profiles
from .load_solid_earth_model import load_solid_earth_numerical_model
from .model_io import write_numerical_model
from .solid_earth_model import SolidEarthNumericalModel
from .study_models import AlnaPlan, Selection, elastic_evidence, generate_model, plan_study
from .study_records import (
    RECIPE,
    AlnaRecipe,
    FileRef,
    Json,
    atomic_json,
    canonical,
    dataclass_record,
    decode_record,
    digest,
    file_ref,
    interruption_guard,
    now,
    owned_path,
    read_json,
    record,
    runtime_identity,
    study_lock,
    verify_file,
)

__all__ = [
    "AlnaRecipe",
    "AlnaPlan",
    "AlnaStudy",
    "StudyStatus",
    "read_recipe",
    "plan_study",
    "prepare_study",
    "run_selected_task",
    "study_progress",
    "study_status",
    "finalize_study",
    "validate_study_execution",
]


@dataclass(frozen=True)
class AlnaStudy:
    """
    Identifies an owned prepared inventory.
    """

    root: Path
    recipe_sha256: str
    task_ids: tuple[str, ...]


@dataclass(frozen=True)
class StudyStatus:
    """
    Reports ordered task states and retained measurements without claiming missing work complete.
    """

    schema: str
    recipe_sha256: str
    state: str
    tasks: tuple[dict[str, Json], ...]
    pending_errors: tuple[dict[str, Json], ...]
    completion_paths: tuple[dict[str, Json], ...]
    measurements: dict[str, Json]


def read_recipe(path: Path, *, verify_sources: bool = True) -> AlnaRecipe:
    """
    Decodes strict JSON and resolves verified input paths relative to its configuration.
    """

    recipe = decode_record(path, RECIPE)

    def resolved(profiles: object) -> object:
        """
        Resolves only explicit profile groups through their strict wire adapter.
        """

        if not isinstance(profiles, dict):

            raise ValueError("profiles must be an object.")

        result = {}

        for name, value in profiles.items():

            reference = reference_from(value)
            source = (path.parent / reference.path).resolve()

            if verify_sources:

                if not source.is_file():

                    raise FileNotFoundError(f"Missing profile: {source}.")

                verify_file(reference, path.parent, owned=False)
            result[name] = asdict(replace(reference, path=str(source)))

        return result

    data = dataclass_record(recipe)
    data["profiles"] = record(resolved(data["profiles"]))

    for group in ("rheologies", "elastic_references"):

        rows = data[group]
        assert isinstance(rows, list)

        for row in rows:

            assert isinstance(row, dict)

            if row.get("profiles") is not None:

                row["profiles"] = record(resolved(row["profiles"]))

    return RECIPE.validate_json(canonical(data))


def snapshot_file(value: Json, root: Path) -> dict[str, Json]:
    """
    Publishes one exact content-addressed profile snapshot.
    """

    reference = reference_from(value)
    source = verify_file(reference, Path.cwd(), owned=False)
    destination = owned_path(root, f"profiles/{reference.sha256}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = source.read_bytes()

    if destination.exists():

        if destination.read_bytes() != content:

            raise ValueError(f"Conflicting owned snapshot: {destination}.")

    else:

        # Same-directory atomic publication also preserves original profile bytes.
        temporary = destination.with_name(f".{uuid4()}.tmp")

        with temporary.open("xb") as stream:

            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, destination)

    return record(
        asdict(
            replace(
                reference,
                path=destination.relative_to(root).as_posix(),
            )
        )
    )


def snapshot_profiles(recipe: AlnaRecipe, root: Path) -> AlnaRecipe:
    """
    Copies verified sources to content-addressed, publish-once owned profiles.
    """

    data = dataclass_record(recipe)
    groups = [data]

    for key in ("rheologies", "elastic_references"):

        rows = data[key]
        assert isinstance(rows, list)
        groups.extend(row for row in rows if isinstance(row, dict))

    for group in groups:

        profiles = group.get("profiles")

        if profiles is None:

            continue

        assert isinstance(profiles, dict)

        for name, value in profiles.items():

            profiles[name] = snapshot_file(value, root)

    return RECIPE.validate_json(canonical(data))


def model_inputs(model: SolidEarthNumericalModel) -> dict[str, Json]:
    """
    Compares serialized physical inputs without symbolic instance identities.
    """

    return model_assumptions(model)


def save_prepared_model(model: SolidEarthNumericalModel, destination: Path) -> None:
    """
    Uses the ALNA serializer in owned temporary storage before atomic input publication.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".preparing-", dir=destination.parent) as staging:

        model.save(Path(staging))
        atomic_json(destination, read_json(Path(staging) / destination.name))


def prepare_selection(
    selection: Selection,
    frozen: AlnaRecipe,
    root: Path,
    recipe_sha256: str,
    evidence: dict[str, dict[str, Json]],
) -> None:
    """
    Prepares one model and its pinned input and compatibility records.
    """

    model = generate_model(selection, frozen, root)
    compatibility = elastic_evidence(model, selection)

    if selection.kind == "reference":

        evidence[selection.task_id] = compatibility

    elif compatibility != evidence[selection.elastic_reference_id]:

        raise ValueError(f"Incompatible elastic reference for {selection.name}.")

    base_path = owned_path(root, f"models/{selection.task_id}.json")

    if base_path.exists():

        previous = load_solid_earth_numerical_model(selection.task_id, base_path.parent)

        if model_inputs(previous) != model_inputs(model):

            raise ValueError("Existing prepared model differs from recipe.")

    else:

        save_prepared_model(model, base_path)

    parameter_path = owned_path(root, f"parameter_lines/{selection.task_id}.jsonl")
    atomic_json(parameter_path, {p.symbol: p.value for p in selection.parameters})
    period_path = owned_path(root, f"period_tab_per_degree/{selection.task_id}.json")
    atomic_json(period_path, selection.periods_years)
    task = {
        "schema": "alna.study.task/v1",
        **asdict(selection),
        "recipe_sha256": recipe_sha256,
        "integration": asdict(frozen.integration),
        "compatibility": compatibility,
        "base_model": asdict(file_ref(base_path, root, "prepared model")),
        "parameter_line": asdict(file_ref(parameter_path, root, "physical parameters")),
        "period_table": asdict(file_ref(period_path, root, "periods in years")),
        "expected_output": (
            f"attempts/{selection.task_id}/<attempt_id>/result/" f"{selection.task_id}.json"
        ),
    }
    atomic_json(owned_path(root, f"tasks/{selection.task_id}.json"), task)


def prepare_study(recipe: AlnaRecipe, root: Path) -> AlnaStudy:
    """
    Prepares immutable recipes, models and associations without numerical integration.
    """

    validate_output_directory(root, "alna")
    root = root.resolve()
    plan = plan_study(recipe)
    study = AlnaStudy(root, plan.recipe_sha256, tuple(task.task_id for task in plan.tasks))

    with study_lock(root, "prepare"):

        if (root / "study.json").exists():

            existing = object_record(root / "study.json", "study.record/v1")

            if existing["recipe_sha256"] != plan.recipe_sha256:

                raise ValueError("Named study already contains a different recipe.")

        frozen = snapshot_profiles(recipe, root)

        if not (root / "study.json").exists():

            atomic_json(
                root / "study.json",
                {
                    "schema": "study.record/v1",
                    "recipe": asdict(frozen),
                    "recipe_sha256": plan.recipe_sha256,
                    "requested_task_ids": study.task_ids,
                    "scheduler_logs": [],
                },
            )

        prepared_plan = plan_study(frozen)
        evidence: dict[str, dict[str, Json]] = {}

        for selection in prepared_plan.tasks:

            prepare_selection(selection, frozen, root, plan.recipe_sha256, evidence)

    finalize_study(root)
    return study


def event(attempt: Path, state: str, reason: str | None = None) -> None:
    """
    Appends one immutable event within the held task lock.
    """

    events = attempt / "events"
    sequence = len(tuple(events.glob("*.json"))) + 1
    atomic_json(
        events / f"{sequence:06d}.json",
        {
            "sequence": sequence,
            "at": now(),
            "state": state,
            "reason": reason,
        },
    )


def attempt_state(attempt: Path) -> str:
    """
    Reads the terminal or most recent immutable event.
    """

    events = sorted((attempt / "events").glob("*.json"))
    return str(object_record(events[-1])["state"]) if events else "prepared"


def measure_attempt(manifest: dict[str, Json], start: float, cpu: float) -> dict[str, Json]:
    """
    Reports task timings and process lifetime peak RSS with explicit scope.
    """

    request = manifest["request"]
    assert isinstance(request, dict)
    measured = request["measure_resources"] is True
    measurements = {
        "wall_seconds": perf_counter() - start if measured else None,
        "cpu_seconds": process_time() - cpu if measured else None,
        "peak_rss_bytes": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 if measured else None
        ),
        "scope": "task wall/CPU; process lifetime peak RSS",
        "method": "perf_counter/process_time/getrusage Linux ru_maxrss",
        "unavailable_reason": (None if measured else "Resource measurement not requested."),
    }
    return measurements


def completion_record(
    task: dict[str, Json],
    attempt: Path,
    measurements: dict[str, Json],
    model: SolidEarthNumericalModel,
    model_reference: FileRef,
) -> dict[str, Json]:
    """
    Builds completion evidence from verified resident arrays and an exact-byte write receipt.
    """

    task_id = str(task["task_id"])
    attempt_id = attempt.name
    periods = task["periods_years"]
    assert isinstance(periods, dict)
    verification = {
        "verified_at": now(),
        "verifier_identity": digest(runtime_identity()),
        "compute_tides": False,
        "compute_partials": False,
        "degrees": sorted(int(degree) for degree in periods),
        "samples_per_degree": {
            degree: len(values) for degree, values in periods.items() if isinstance(values, list)
        },
        "finite_response": True,
        "shape_verified": True,
        "source_hashes_verified": True,
    }
    completion = {
        "schema": "alna.study.completion/v1",
        "task_id": task_id,
        "task_sha256": digest(task),
        "attempt_id": attempt_id,
        "model": asdict(model_reference),
        "period_table": task["period_table"],
        "parameters": task["parameters"],
        "components": task["components"],
        "structure": model.solid_earth_parameters.model.structure_parameters.model_dump(),
        "boundaries": ["load", "shear", "potential"],
        "response_components": ["h", "l", "k"],
        "frame": FRAME,
        "elastic_reference_id": task["elastic_reference_id"],
        "compatibility": task["compatibility"],
        "verification": verification,
        "measurements": measurements,
    }
    return completion


def compute_attempt(
    root: Path, task: dict[str, Json], attempt: Path, manifest: dict[str, Json]
) -> Path:
    """
    Computes and publishes one owned attempt with no derivative or tide path.
    """

    task_id = str(task["task_id"])
    start, cpu = perf_counter(), process_time()
    result = attempt / "result" / f"{task_id}.json"

    try:

        model, periods = prepared_inputs(root, task)
        assumptions = model_assumptions(model)

        if model.solid_earth_parameters.compute_partials:

            raise ValueError("Prepared model must disable partial derivatives.")

        assert isinstance(manifest["selection"], list)

        if any(
            isinstance(item, dict)
            and item.get("task_id") == task_id
            and item.get("save_intermediates") is True
            for item in manifest["selection"]
        ):

            save_modulus_profiles(
                model,
                np.unique(
                    np.concatenate([np.asarray(values, dtype=float) for values in periods.values()])
                ),
                attempt / "intermediates",
            )

        model.compute_love_numbers(
            {int(degree): np.asarray(values, dtype=float) for degree, values in periods.items()},
            path=result.parent,
            format_name=False,
            save_result=False,
        )
        verify_numerical_model(model, task, periods, assumptions)

        if manifest["runtime_identity"] != runtime_identity():

            raise ValueError("Source identity changed during computation.")

        measurements = measure_attempt(manifest, start, cpu)
        model_reference = write_numerical_model(model, result, root)
        completion = completion_record(task, attempt, measurements, model, model_reference)
        atomic_json(attempt / "measurements.json", measurements)
        atomic_json(attempt / "completion.json", completion)
        atomic_json(owned_path(root, f"completions/{task_id}.json"), completion)
        event(attempt, "completed")
        return owned_path(root, f"completions/{task_id}.json")

    except BaseException as error:

        if not (attempt / "measurements.json").exists():

            atomic_json(attempt / "measurements.json", measure_attempt(manifest, start, cpu))

        event(
            attempt,
            ("interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"),
            str(error),
        )
        raise


def run_selected_task(
    root: Path,
    execution_manifest: Path,
    task_index: int,
    task: dict[str, Json],
    manifest: dict[str, Json],
) -> Path:
    """
    Runs an authenticated selection using the same full-lifetime ownership and retry rules.
    """

    task_id = str(task["task_id"])
    verifier = CompletionVerifier(root)
    reference_id = str(task["elastic_reference_id"])

    if reference_id != task_id:

        verifier.verify(reference_id)

    with study_lock(root, task_id), interruption_guard():

        completion_path = owned_path(root, f"completions/{task_id}.json")

        if completion_path.exists():

            verifier.verify(task_id)
            atomic_json(
                root / "attempts" / "verifications" / f"{uuid4()}.json",
                {
                    "task_id": task_id,
                    "verified_at": now(),
                    "execution_manifest": str(execution_manifest),
                },
            )
            return completion_path

        attempts_root = owned_path(root, f"attempts/{task_id}")

        for previous in attempts_root.glob("*"):

            if previous.is_dir() and attempt_state(previous) in ("running", "prepared"):

                event(
                    previous,
                    "interrupted",
                    "Previous owner released lock without terminal evidence.",
                )

        attempt_id = str(uuid4())
        attempt = attempts_root / attempt_id
        atomic_json(
            attempt / "request.json",
            {
                "execution_manifest": str(execution_manifest),
                "task_index": task_index,
                "owner": {
                    "host": platform.node(),
                    "pid": os.getpid(),
                    "owner_uuid": attempt_id,
                    "started_at": now(),
                    "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
                },
                "effective_arguments": [
                    "--not_compute_tides",
                    "--not_compute_partials",
                ],
            },
        )
        event(attempt, "running")
        return compute_attempt(root, task, attempt, manifest)


def study_status(
    root: Path, *, read_only: bool = False, verification: CompletionVerifier | None = None
) -> StudyStatus:
    """
    Reconciles frozen inventory with authoritative completions and retained attempt evidence.
    """

    with nullcontext() if read_only else study_lock(root, "status"):

        study = object_record(root / "study.json", "study.record/v1")
        ids = study["requested_task_ids"]
        assert isinstance(ids, list)
        tasks: list[dict[str, Json]] = []
        completions: list[dict[str, Json]] = []
        measurements: dict[str, Json] = {}
        verification = verification_operation(root, verification)

        for task_id in ids:

            assert isinstance(task_id, str)
            attempts = sorted(
                (root / "attempts" / task_id).glob("*"),
                key=lambda path: path.stat().st_mtime_ns,
            )
            attempt = attempts[-1] if attempts else None
            state = attempt_state(attempt) if attempt else "prepared"
            path = owned_path(root, f"completions/{task_id}.json")

            if path.exists():

                verification.verify(task_id)
                state = "completed"
                completions.append(dataclass_record(file_ref(path, root, "completion")))

            tasks.append(
                {
                    "task_id": task_id,
                    "state": state,
                    "attempt_id": attempt.name if attempt else None,
                }
            )
            measurements[task_id] = [
                {
                    "attempt_id": previous.name,
                    "values": object_record(previous / "measurements.json"),
                }
                for previous in attempts
                if (previous / "measurements.json").exists()
            ]

        states = {str(task["state"]) for task in tasks}
        state = next(
            (
                candidate
                for candidate in ("running", "failed", "interrupted", "prepared")
                if candidate in states
            ),
            "completed",
        )
        status = StudyStatus(
            "study.status/v1",
            str(study["recipe_sha256"]),
            state,
            tuple(tasks),
            (),
            tuple(completions),
            measurements,
        )

        if not read_only:

            atomic_json(root / "status.json", asdict(status), replace=True)
        return status


def finalize_study(root: Path) -> StudyStatus:
    """
    Certifies reduction and its final status in one operation without decoding shared arrays twice.
    """

    verification = CompletionVerifier(root)
    reduce_collection(root, verification=verification)
    return study_status(root, verification=verification)


def study_progress(root: Path) -> dict[str, Json]:
    """
    Reports operational markers only; this read-only view never certifies scientific payloads.
    """

    study = object_record(root / "study.json", "study.record/v1")
    ids = study["requested_task_ids"]
    assert isinstance(ids, list)
    rows: list[Json] = []

    for task_id in ids:

        if not isinstance(task_id, str):

            raise ValueError("Invalid operational task inventory.")

        path = owned_path(root, f"completions/{task_id}.json")
        completed = path.exists()

        if completed:

            marker = object_record(path, "alna.study.completion/v1")

            if marker.get("task_id") != task_id or not isinstance(marker.get("attempt_id"), str):

                raise ValueError("Malformed operational completion association.")

        rows.append({"task_id": task_id, "state": "reported_completed" if completed else "pending"})

    return {
        "schema": "alna.study.progress/v1",
        "assurance": "operational markers only; scientific content has not been verified",
        "recipe_sha256": study["recipe_sha256"],
        "tasks": rows,
    }


def validate_study_execution(
    study: AlnaStudy, request: ExecutionRequest, intermediates: tuple[str, ...]
) -> None:
    """
    Validates complete coordinator bindings independently of its submission backend.
    """

    prepared = object_record(study.root / "study.json", "study.record/v1")

    if (
        prepared["requested_task_ids"] != list(study.task_ids)
        or prepared["recipe_sha256"] != study.recipe_sha256
    ):

        raise ValueError("Study handle does not match the entire prepared inventory.")

    if request.batches is not None:

        raise ValueError("ALNA studies do not accept load batch widths.")

    if not set(intermediates) <= set(study.task_ids):

        raise ValueError("Diagnostic selections must belong to the study inventory.")
