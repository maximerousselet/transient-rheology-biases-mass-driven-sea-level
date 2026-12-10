"""
Consumes certified ALNA collections without importing the producer or discovering model files.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .contracts import InputProvenance, ModelSelection, ResponseSource
from .response_io import BOUNDARIES, COMPONENTS, REFERENCE_FRAME, read_samples
from .study_records import (
    FileRef,
    Json,
    decode,
    digest,
    exact,
    file_ref,
    identity,
    mapping,
    owned_path,
    read_json,
    strings,
)

__all__ = [
    "CertifiedEntry",
    "CertifiedCollection",
    "owned_ref",
    "verify_model",
    "read_entry",
    "read_collection",
    "validate_periods",
    "verify_claims",
    "verify_task_identity",
    "producer_defaults",
    "producer_recipe_digest",
    "verify_worker_selection",
    "read_selected_entries",
]


@dataclass(frozen=True)
class CertifiedEntry:
    """
    Carries verified numerical bytes and their immutable completion association.
    """

    task_id: str
    elastic_reference_id: str
    completion: FileRef
    response: ResponseSource
    compatibility: dict[str, Json]


@dataclass(frozen=True)
class CertifiedCollection:
    """
    Retains certified entries and selected targets in producer order.
    """

    recipe_sha256: str
    collection: FileRef
    entries: tuple[CertifiedEntry, ...]
    targets: tuple[CertifiedEntry, ...]
    references: tuple[CertifiedEntry, ...]

    def selection(self, target_id: str) -> ModelSelection:
        """
        Resolves one explicitly associated elastic reference without adjacency inference.
        """

        target = next(item for item in self.targets if item.task_id == target_id)
        reference = next(
            item for item in self.entries if item.task_id == target.elastic_reference_id
        )
        return ModelSelection(target.response, reference.response, REFERENCE_FRAME)


def owned_ref(value: Json, root: Path) -> FileRef:
    """
    Decodes and verifies one owned file reference before parsing its bytes.
    """

    reference = decode(FileRef, value)
    reference.source(root, owned=True)
    return reference


def verify_model(root: Path, task: dict[str, Json], completion: dict[str, Json]) -> ResponseSource:
    """
    Reloads saved arrays and checks effective flags, structure and period association.
    """

    model_ref = owned_ref(completion["model"], root)
    period_ref = owned_ref(completion["period_table"], root)
    model_source = model_ref.source(root, owned=True)
    model = mapping(read_json(model_source.path))
    base = mapping(read_json(owned_ref(task["base_model"], root).source(root, owned=True).path))
    parameters = mapping(model["solid_earth_parameters"])
    settings = mapping(parameters["model"])
    flags = exact(
        task["components"],
        "viscous_component transient_component"
        + (
            " use_adimensionalization_tau_0"
            if "use_adimensionalization_tau_0" in mapping(task["components"])
            else ""
        ),
    )

    if any(not isinstance(value, bool) for value in flags.values()):

        raise ValueError("Effective component flags must be explicit booleans.")

    effective_checks = (
        model.get("name") == task["task_id"],
        parameters == base.get("solid_earth_parameters"),
        parameters.get("compute_partials") is False,
        producer_defaults(settings.get("component_parameters")) == producer_defaults(flags),
        settings.get("structure_parameters") == completion["structure"],
        model.get("layer_models") == base.get("layer_models"),
    )

    if not all(effective_checks):

        raise ValueError("Completed model settings or physical layers disagree with frozen task.")

    if model_ref.path != str(task["expected_output"]).replace(
        "<attempt_id>", str(completion["attempt_id"])
    ):

        raise ValueError("Model output does not belong to the certified attempt.")

    periods = mapping(read_json(period_ref.source(root, owned=True).path))

    if (
        periods != task["periods_years"]
        or not {"1", "2"}.issubset(periods)
        or any(
            not degree.isdecimal() or int(degree) < 1 or str(int(degree)) != degree
            for degree in periods
        )
    ):

        raise ValueError("Period association or canonical sampled-degree inventory mismatch.")

    validate_periods(periods)

    elastic = flags["viscous_component"] is False and flags["transient_component"] is False
    response = ResponseSource(
        model_source,
        period_ref.source(root, owned=True),
        f"Certified completion {completion['task_id']}; task SHA256 {completion['task_sha256']}",
        elastic,
    )
    verify_claims(completion, periods, response)

    return response


def read_entry(
    root: Path, reference: FileRef, expected_id: str, recipe_sha256: str
) -> CertifiedEntry:
    """
    Checks task, winning attempt, source hashes and actual numerical response bytes.
    """

    path = reference.source(root, owned=True).path

    if path != owned_path(root, f"completions/{expected_id}.json").resolve():

        raise ValueError("Collection entry path disagrees with the requested task.")

    completion = exact(
        read_json(path),
        "schema task_id task_sha256 attempt_id model period_table parameters components structure "
        "boundaries response_components frame elastic_reference_id compatibility "
        "verification measurements",
        "alna.study.completion/v1",
    )
    task = exact(
        read_json(owned_path(root, f"tasks/{expected_id}.json")),
        "schema task_id recipe_sha256 kind name profiles model components parameters integration "
        "periods_years elastic_reference_id compatibility base_model parameter_line "
        "period_table expected_output",
        "alna.study.task/v1",
    )

    if (
        completion["task_id"] != expected_id
        or task["task_id"] != expected_id
        or task["recipe_sha256"] != recipe_sha256
        or digest(task) != completion["task_sha256"]
    ):

        raise ValueError("Collection task/hash association mismatch.")

    if (
        task["kind"] not in ("reference", "rheology")
        or completion["boundaries"] != BOUNDARIES
        or completion["response_components"] != COMPONENTS
        or completion["frame"] != REFERENCE_FRAME
    ):

        raise ValueError("Collection task/hash/frame association mismatch.")

    verify_task_identity(task, expected_id)

    attempt = completion["attempt_id"]

    if not isinstance(attempt, str):

        raise ValueError("Completion attempt ID must be a string.")

    attempt_path = owned_path(root, f"attempts/{expected_id}/{attempt}/completion.json")

    if path.read_bytes() != attempt_path.read_bytes():

        raise ValueError("Winning completion differs from immutable attempt evidence.")

    for field in (
        "period_table",
        "parameters",
        "components",
        "elastic_reference_id",
        "compatibility",
    ):

        if completion[field] != task[field]:

            raise ValueError(f"Completion {field} differs from frozen task.")

    for field in ("parameter_line", "base_model", "period_table"):

        owned_ref(task[field], root)

    for item in mapping(task["profiles"]).values():

        owned_ref(item, root)

    integration = mapping(task["integration"])

    if (
        integration.get("compute_tides") is not False
        or integration.get("compute_partials") is not False
    ):

        raise ValueError("Certified integrations must disable tides and partials.")

    reference_id = completion["elastic_reference_id"]

    if not isinstance(reference_id, str):

        raise ValueError("Missing explicit elastic reference ID.")

    return CertifiedEntry(
        expected_id,
        reference_id,
        reference,
        replace(
            verify_model(root, task, completion),
            association_evidence=(
                f"Certified completion SHA256 {reference.sha256}; "
                f"task SHA256 {completion['task_sha256']}"
            ),
        ),
        mapping(completion["compatibility"]),
    )


def producer_defaults(item: Json) -> Json:
    """
    Omits ALNA's default reference-time flag at every nested recipe level.
    """

    if isinstance(item, dict):

        return {
            key: producer_defaults(child)
            for key, child in item.items()
            if not (key == "use_adimensionalization_tau_0" and child is False)
        }

    if isinstance(item, list):

        return [producer_defaults(child) for child in item]

    return item


def producer_recipe_digest(value: Json) -> str:
    """
    Applies the producer's optional-override and coefficient-order normalization before hashing.
    """

    recipe = mapping(identity(producer_defaults(value)))

    for group in ("rheologies", "elastic_references"):

        if group not in recipe:

            continue

        rows = recipe[group]

        if not isinstance(rows, list):

            raise ValueError("Producer recipe rows must be arrays.")

        for item in rows:

            row = mapping(item)

            for optional in ("profiles", "model"):

                if row.get(optional) is None:

                    row.pop(optional, None)

            parameters = row.get("parameters")

            if not isinstance(parameters, list):

                raise ValueError("Producer parameters must be an array.")

            row["parameters"] = sorted(parameters, key=lambda item: str(mapping(item)["symbol"]))

    return digest(recipe)


def verify_worker_selection(
    source: InputProvenance, target_id: Json, expected: ModelSelection
) -> None:
    """
    Verifies a pinned worker's selected model and control without opening unrelated models.
    """

    if not isinstance(target_id, str):

        raise ValueError("Worker target must identify a certified model.")

    collection = read_collection(source.path, (target_id,), selected_only=True)

    if (
        collection.collection.sha256 != source.sha256
        or collection.collection.size_bytes != source.size_bytes
        or collection.selection(target_id) != expected
    ):

        raise ValueError("Worker response differs from its pinned certified collection.")


def read_selected_entries(
    root: Path,
    requested: tuple[str, ...],
    references: list[Json],
    recipe_sha: str,
    target_ids: tuple[str, ...],
) -> tuple[CertifiedEntry, ...]:
    """
    Certifies explicit targets and their controls once, retaining producer order.
    """

    entries = tuple(
        read_entry(root, decode(FileRef, value), task_id, recipe_sha)
        for task_id, value in zip(requested, references, strict=True)
        if task_id in target_ids
    )
    controls = {entry.elastic_reference_id for entry in entries} - {
        entry.task_id for entry in entries
    }
    entries += tuple(
        read_entry(root, decode(FileRef, value), task_id, recipe_sha)
        for task_id, value in zip(requested, references, strict=True)
        if task_id in controls
    )
    return tuple(sorted(entries, key=lambda entry: requested.index(entry.task_id)))


def read_collection(
    path: Path, target_ids: tuple[str, ...] | None = None, *, selected_only: bool = False
) -> CertifiedCollection:
    """
    Verifies all entries by default, or only explicit targets and controls for pinned workers.
    """

    path = path.resolve()
    root = path.parent
    collection = exact(
        read_json(path),
        "schema study recipe_sha256 requested_task_ids load_target_ids entries complete",
        "alna.study.collection/v1",
    )

    if collection["complete"] is not True:

        raise ValueError(f"{path}: ALNA collection is incomplete.")

    requested = strings(collection["requested_task_ids"])
    targets = strings(collection["load_target_ids"])
    study = exact(
        read_json(root / "study.json"),
        "schema recipe recipe_sha256 requested_task_ids scheduler_logs",
        "study.record/v1",
    )
    recipe_sha = collection["recipe_sha256"]

    if (
        not isinstance(recipe_sha, str)
        or study["recipe_sha256"] != recipe_sha
        or producer_recipe_digest(study["recipe"]) != recipe_sha
        or study["requested_task_ids"] != list(requested)
    ):

        raise ValueError("Collection recipe or frozen inventory mismatch.")

    references = collection["entries"]

    if not isinstance(references, list) or len(references) != len(requested):

        raise ValueError("Collection must certify every requested task, including controls.")

    if target_ids is not None and (
        not target_ids
        or len(set(target_ids)) != len(target_ids)
        or not set(target_ids) <= set(requested)
    ):

        raise ValueError("Requested targets are missing or duplicated in the certified collection.")

    if selected_only and target_ids is None:

        raise ValueError("Scoped collection verification requires explicit targets.")

    entries = (
        read_selected_entries(root, requested, references, recipe_sha, target_ids or ())
        if selected_only
        else tuple(
            read_entry(root, decode(FileRef, value), task_id, recipe_sha)
            for task_id, value in zip(requested, references, strict=True)
        )
    )
    by_id = {entry.task_id: entry for entry in entries}

    if not selected_only and targets != tuple(
        task_id
        for task_id in requested
        if mapping(read_json(owned_path(root, f"tasks/{task_id}.json")))["kind"] == "rheology"
    ):

        raise ValueError("Load targets differ from the frozen rheology inventory.")

    for entry in entries:

        control = by_id.get(entry.elastic_reference_id)

        if (
            control is None
            or not control.response.elastic
            or control.elastic_reference_id != control.task_id
            or control.compatibility != entry.compatibility
        ):

            raise ValueError(f"Missing or incompatible elastic reference: {entry.task_id}.")

    selected = tuple(
        by_id[item]
        for item in (targets if target_ids is None else requested)
        if target_ids is None or item in target_ids
    )
    return CertifiedCollection(
        recipe_sha,
        file_ref(path, root, "collection"),
        entries,
        selected,
        tuple(entry for entry in entries if entry.elastic_reference_id == entry.task_id),
    )


def validate_periods(periods: dict[str, Json]) -> None:
    """
    Requires ordered finite positive period samples at each exact degree.
    """

    for degree, values in periods.items():

        if (
            not isinstance(values, list)
            or not values
            or any(type(value) not in (float, int) for value in values)
        ):

            raise ValueError(f"Invalid periods at degree {degree}.")

        numeric = np.asarray(values, dtype=float)

        if np.any(numeric <= 0) or np.any(np.diff(numeric) <= 0):

            raise ValueError(f"Periods must be positive and increasing at degree {degree}.")


def verify_claims(
    completion: dict[str, Json], periods: dict[str, Json], response: ResponseSource
) -> None:
    """
    Reloads actual arrays before accepting the producer verification claims.
    """

    read_samples(response, compact=True)
    verification = exact(
        completion["verification"],
        "verified_at verifier_identity compute_tides compute_partials degrees samples_per_degree "
        "finite_response shape_verified source_hashes_verified",
    )

    if (
        verification["compute_tides"] is not False
        or verification["compute_partials"] is not False
        or any(
            verification[key] is not True
            for key in ("finite_response", "shape_verified", "source_hashes_verified")
        )
        or verification["degrees"] != sorted(int(degree) for degree in periods)
        or verification["samples_per_degree"]
        != {degree: len(values) for degree, values in periods.items() if isinstance(values, list)}
    ):

        raise ValueError("Malformed completion verification claims.")


def verify_task_identity(task: dict[str, Json], expected_id: str) -> None:
    """
    Recomputes the exact portable producer identity independently of local runtime.
    """

    projection = {
        key: task[key]
        for key in (
            "kind",
            "profiles",
            "model",
            "components",
            "parameters",
            "integration",
            "periods_years",
        )
    }
    projection["schema"] = "alna.study.identity/v1"

    if task["kind"] == "rheology":

        projection["elastic_reference_id"] = task["elastic_reference_id"]

    if "alna-" + digest(identity(producer_defaults(projection))) != expected_id:

        raise ValueError("ALNA scientific task identity mismatch.")
