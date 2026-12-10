"""
Verifies immutable ALNA numerical completions and reduces certified collections.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import TypeAdapter
from pydantic.dataclasses import dataclass

from .load_solid_earth_model import load_solid_earth_numerical_model, numerical_model_from_content
from .model_io import read_verified_bytes, read_verified_object
from .solid_earth_model import SolidEarthNumericalModel
from .study_records import (
    CONFIG,
    DIGEST,
    Components,
    FileRef,
    Json,
    Parameter,
    Structure,
    atomic_json,
    canonical,
    digest,
    file_ref,
    owned_path,
    read_json,
    record,
    runtime_identity,
    study_lock,
)

FRAME = "ALNA isomorphic (zero external degree-one potential)"
FILE_REF = TypeAdapter(FileRef)


@dataclass(frozen=True, config=CONFIG)
class CompletionIdentity:
    """
    Associates immutable completion bytes with one scientific task and attempt.
    """

    schema: Literal["alna.study.completion/v1"]
    task_id: str
    task_sha256: DIGEST
    attempt_id: str


@dataclass(frozen=True, config=CONFIG)
class CompletionScience(CompletionIdentity):
    """
    Records effective physical assumptions and explicit response provenance.
    """

    period_table: FileRef
    parameters: tuple[Parameter, ...]
    components: Components
    structure: Structure
    frame: str
    elastic_reference_id: str
    compatibility: dict[str, Json]


@dataclass(frozen=True, config=CONFIG)
class CollectionEntry(CompletionScience):
    """
    Maps the complete certified completion/v1 record to a frozen public carrier.
    """

    model: FileRef
    boundaries: tuple[str, ...]
    response_components: tuple[str, ...]
    verification: dict[str, Json]
    measurements: dict[str, Json]

    @property
    def completion(self) -> dict[str, Json]:
        """
        Exposes the corresponding JSON record for consumers using wire mappings.
        """

        return record(asdict(self))


COLLECTION_ENTRY = TypeAdapter(CollectionEntry)


def object_record(path: Path, schema: str | None = None) -> dict[str, Json]:
    """
    Reads an object and checks its exact wire version when supplied.
    """

    value = read_json(path)

    if not isinstance(value, dict) or (schema is not None and value.get("schema") != schema):

        raise ValueError(f"{path}: invalid object or schema {schema}.")

    return value


def reference_from(value: Json) -> FileRef:
    """
    Decodes a strict pinned file record.
    """

    return FILE_REF.validate_json(canonical(value))


def verify_response(
    model: SolidEarthNumericalModel, task: dict[str, Json], periods: dict[str, Json]
) -> None:
    """
    Checks all complex response arrays, elastic constants and degree-one structural zeros.
    """

    if set(model.love_numbers) != {"real", "imag"}:

        raise ValueError("Missing complex response components.")

    components = task["components"]
    assert isinstance(components, dict)
    elastic = not components["viscous_component"] and not components["transient_component"]

    for part, degrees in model.love_numbers.items():

        if {str(degree) for degree in degrees} != set(periods):

            raise ValueError("Completed degree coverage differs from period table.")

        for degree, values in degrees.items():

            samples = periods[str(degree)]
            assert isinstance(samples, list)

            if values.shape != (len(samples), 3, 3) or not np.isfinite(values).all():

                raise ValueError(f"Invalid finite response shape for degree {degree}.")

            if degree == 1 and (
                not np.all(values[:, :, 2] == 0) or not np.all(values[:, 1:, :] == 0)
            ):

                raise ValueError("Invalid isomorphic degree-one potential response.")

            if elastic and (
                (part == "imag" and np.any(values != 0)) or not np.all(values == values[:1])
            ):

                raise ValueError("Elastic response is not a real frequency-independent constant.")

    if any(parameters for parameters in model.love_number_partials.values()):

        raise ValueError("Unexpected parameter derivatives in Love-number-only completion.")


def model_assumptions(model: SolidEarthNumericalModel) -> dict[str, Json]:
    """
    Captures the prepared physical inputs before integration mutates response arrays.
    """

    return record(
        {
            "name": model.name,
            "parameters": model.solid_earth_parameters.model_dump(),
            "layers": [
                layer.to_serializable(model.solid_earth_parameters.model.resolved_radius_unit)
                for layer in model.layer_models
            ],
        }
    )


def prepared_inputs(
    root: Path, task: dict[str, Json]
) -> tuple[SolidEarthNumericalModel, dict[str, Json]]:
    """
    Consumes and authenticates selected prepared inputs exactly once before calculation.
    """

    read_verified_bytes(reference_from(task["parameter_line"]), root)

    profiles = task["profiles"]
    assert isinstance(profiles, dict)

    for reference in profiles.values():

        read_verified_bytes(reference_from(reference), root)

    periods = read_verified_object(reference_from(task["period_table"]), root)

    if periods != task["periods_years"]:

        raise ValueError("Period table does not match the frozen task.")

    model = numerical_model_from_content(
        read_verified_object(reference_from(task["base_model"]), root)
    )
    return model, periods


def verify_numerical_model(
    model: SolidEarthNumericalModel,
    task: dict[str, Json],
    periods: dict[str, Json],
    assumptions: dict[str, Json],
) -> None:
    """
    Validates resident arrays and exact prepared physical inputs without scientific file access.
    """

    if (
        model.name != task["task_id"]
        or model.solid_earth_parameters.compute_partials
        or model.solid_earth_parameters.model.component_parameters.model_dump()
        != task["components"]
    ):

        raise ValueError("Effective model settings disagree with frozen task.")

    if model_assumptions(model) != assumptions:

        raise ValueError("Completed physical parameters differ from prepared layers.")

    verify_response(model, task, periods)


def numerical_verification(
    root: Path,
    task: dict[str, Json],
    model_path: Path,
    model: SolidEarthNumericalModel | None = None,
) -> None:
    """
    Independently consumes saved numerical evidence using the resident-array verifier.
    """

    base, periods = prepared_inputs(root, task)

    if model is None:

        model = load_solid_earth_numerical_model(model_path.stem, model_path.parent)

    verify_numerical_model(model, task, periods, model_assumptions(base))


def verify_evidence(
    task: dict[str, Json],
    completion: dict[str, Json],
    model_path: Path,
    model: SolidEarthNumericalModel | None = None,
) -> None:
    """
    Checks exact completion claims and their bound verifier and resolved structure.
    """

    verification = completion["verification"]
    periods = task["periods_years"]
    assert isinstance(verification, dict) and isinstance(periods, dict)
    expected_verification = {
        "verified_at",
        "verifier_identity",
        "compute_tides",
        "compute_partials",
        "degrees",
        "samples_per_degree",
        "finite_response",
        "shape_verified",
        "source_hashes_verified",
    }

    if (
        set(verification) != expected_verification
        or verification["compute_tides"] is not False
        or verification["compute_partials"] is not False
        or any(
            verification[key] is not True
            for key in ("finite_response", "shape_verified", "source_hashes_verified")
        )
        or verification["samples_per_degree"]
        != {degree: len(values) for degree, values in periods.items() if isinstance(values, list)}
    ):

        raise ValueError("Malformed numerical verification evidence.")

    if verification["degrees"] != sorted(int(degree) for degree in periods):

        raise ValueError("Verification degree inventory mismatch.")

    if verification["verifier_identity"] != digest(runtime_identity()):

        raise ValueError("Completed numerical evidence belongs to another runtime/source identity.")

    if model is None:

        model = load_solid_earth_numerical_model(model_path.stem, model_path.parent)

    if (
        completion["structure"]
        != model.solid_earth_parameters.model.structure_parameters.model_dump()
    ):

        raise ValueError("Completion resolved structure disagrees with numerical model.")


def verify_completion_record(
    root: Path, task_id: str, verifier: "CompletionVerifier"
) -> CollectionEntry:
    """
    Verifies authoritative task, attempt and numerical associations without rewriting evidence.
    """

    task = object_record(owned_path(root, f"tasks/{task_id}.json"), "alna.study.task/v1")
    path = owned_path(root, f"completions/{task_id}.json")
    completion = object_record(path, "alna.study.completion/v1")
    expected_keys = {
        "schema",
        "task_id",
        "task_sha256",
        "attempt_id",
        "model",
        "period_table",
        "parameters",
        "components",
        "structure",
        "boundaries",
        "response_components",
        "frame",
        "elastic_reference_id",
        "compatibility",
        "verification",
        "measurements",
    }

    if set(completion) != expected_keys or completion["task_id"] != task_id:

        raise ValueError("Malformed completion fields or task association.")

    if completion["task_sha256"] != digest(task):

        raise ValueError("Completion task hash mismatch.")

    attempt = completion["attempt_id"]
    assert isinstance(attempt, str)

    if (
        path.read_bytes()
        != owned_path(root, f"attempts/{task_id}/{attempt}/completion.json").read_bytes()
    ):

        raise ValueError("Winning completion differs from immutable attempt evidence.")

    for field in (
        "period_table",
        "parameters",
        "components",
        "elastic_reference_id",
        "compatibility",
    ):

        if completion[field] != task[field]:

            raise ValueError(f"Completion {field} disagrees with task.")

    if (
        completion["boundaries"] != ["load", "shear", "potential"]
        or completion["response_components"] != ["h", "l", "k"]
        or completion["frame"] != FRAME
    ):

        raise ValueError("Unsupported response ordering or frame.")

    model_reference = reference_from(completion["model"])
    model_path = owned_path(root, model_reference.path)
    expected_output = str(task["expected_output"]).replace("<attempt_id>", attempt)

    if model_path != owned_path(root, expected_output):

        raise ValueError("Completed model does not belong to its attempt.")

    model = numerical_model_from_content(read_verified_object(model_reference, root))
    verify_evidence(task, completion, model_path, model)
    numerical_verification(root, task, model_path, model)
    reference_id = task["elastic_reference_id"]
    assert isinstance(reference_id, str)

    if reference_id != task_id:

        reference_task = object_record(owned_path(root, f"tasks/{reference_id}.json"))

        if task["compatibility"] != reference_task["compatibility"]:

            raise ValueError("Elastic-reference compatibility mismatch.")

        verifier.verify(reference_id)

    return COLLECTION_ENTRY.validate_json(canonical(completion))


class CompletionVerifier:
    """
    Certifies each selected task/control once within a single coordinator operation.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.entries: dict[str, CollectionEntry] = {}
        self.visiting: set[str] = set()

    def verify(self, task_id: str) -> CollectionEntry:
        """
        Reuses only successful operation-local evidence and rejects control cycles.
        """

        if task_id in self.entries:

            return self.entries[task_id]

        if task_id in self.visiting:

            raise ValueError("Cyclic elastic-reference association.")

        self.visiting.add(task_id)

        try:

            entry = verify_completion_record(self.root, task_id, self)
            self.entries[task_id] = entry
            return entry

        finally:

            self.visiting.remove(task_id)


def verification_operation(
    root: Path, existing: CompletionVerifier | None = None
) -> CompletionVerifier:
    """
    Requires reused certification to belong to the same coordinator study root.
    """

    verifier = existing or CompletionVerifier(root)

    if verifier.root.resolve() != root.resolve():

        raise ValueError("Verification operation belongs to another study root.")

    return verifier


def verify_completion(root: Path, task_id: str) -> CollectionEntry:
    """
    Independently audits exact task, attempt, input and numerical evidence on each call.
    """

    return CompletionVerifier(root).verify(task_id)


def reduce_collection(root: Path, *, verification: CompletionVerifier | None = None) -> Path:
    """
    Rebuilds the collection from the entire frozen inventory under a single writer lock.
    """

    with study_lock(root, "reduction"):

        study = object_record(root / "study.json", "study.record/v1")
        ids = study["requested_task_ids"]
        assert isinstance(ids, list)
        entries: list[Json] = []
        targets: list[Json] = []
        verifier = verification_operation(root, verification)

        for task_id in ids:

            assert isinstance(task_id, str)
            task = object_record(owned_path(root, f"tasks/{task_id}.json"))

            if task["kind"] == "rheology":

                targets.append(task_id)

            completion_path = owned_path(root, f"completions/{task_id}.json")

            if completion_path.exists():

                verifier.verify(task_id)
                entries.append(record(asdict(file_ref(completion_path, root, "completion"))))

        recipe = study["recipe"]
        assert isinstance(recipe, dict)
        collection = {
            "schema": "alna.study.collection/v1",
            "study": recipe["study"],
            "recipe_sha256": study["recipe_sha256"],
            "requested_task_ids": ids,
            "load_target_ids": targets,
            "entries": entries,
            "complete": len(entries) == len(ids),
        }
        path = root / "collection.json"
        atomic_json(path, collection, replace=True)
        return path
