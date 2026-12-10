"""
Imports compatible completed scalar exports without rerunning their numerical reconstruction.
"""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .contracts import CompactRunSpec, OceanMeanTrendResult, RunSpec
from .product_codec import Json as EncodedJson
from .product_codec import array_digest, encode
from .products import (
    digest_file,
    payload_digest,
    read_payload,
    validate_result,
    verify_publication_association,
    write_result,
)
from .study_execution import event, ocean_mean_exports, task_spec, verify_completion
from .study_records import (
    Json,
    LoadStudy,
    atomic_json,
    digest,
    exact,
    file_ref,
    mapping,
    now,
    owned_path,
    read_json,
    strings,
    study_lock,
    wire,
)
from .verification import verification_scope
from .workflow_revisions import current_revision

__all__ = [
    "reuse_intermediate",
    "reuse_identity",
    "read_export",
    "import_result",
    "portable_identity",
]


def reuse_identity(spec: RunSpec) -> str:
    """
    Compares scientific bytes and policies independently of task and collection bookkeeping.
    """

    selection = spec.inputs.response
    inputs = replace(
        spec.inputs,
        sources=tuple(
            source
            for source in spec.inputs.sources
            if source.role != "alna_collection" and not source.role.startswith("alna_completion_")
        ),
        response=replace(
            selection,
            response=replace(selection.response, association_evidence=""),
            elastic_reference=replace(selection.elastic_reference, association_evidence=""),
        ),
    )
    encoded = encode(replace(spec, task_id="reuse", inputs=inputs), array_digest)
    return digest(portable_identity(encoded))


def portable_identity(value: EncodedJson) -> EncodedJson:
    """
    Removes storage paths from encoded scientific contracts while retaining array content hashes.
    """

    if isinstance(value, dict):

        if value.get("kind") == "path":

            return {"kind": "path", "value": "/"}
        return {key: portable_identity(item) for key, item in value.items()}

    if isinstance(value, list):

        return [portable_identity(item) for item in value]
    return value


def read_export(root: Path, task_id: str) -> tuple[Path, OceanMeanTrendResult]:
    """
    Checks archival completion, frozen task binding and payload bytes without requiring old paths.
    """

    completion_path = owned_path(root, f"completions/{task_id}.json")
    completion = mapping(read_json(completion_path))
    completion_keys = "task_id attempt_id result scientific_identity"

    if completion.get("schema") == "load.study.certified-completion/v1":

        completion_keys += " schema certificate ocean_mean_trends_only spec"

    completion = exact(completion, completion_keys)
    attempt = owned_path(root, f"attempts/{task_id}/{completion['attempt_id']}")
    product = owned_path(root, str(completion["result"]))

    if (
        product.is_symlink()
        or completion["task_id"] != task_id
        or completion_path.read_bytes() != (attempt / "completion.json").read_bytes()
        or not product.is_relative_to(attempt / "result")
    ):

        raise ValueError("Invalid archival completion association.")
    marker = mapping(read_json(product / "complete.json"))
    marker_keys = "schema_version spec_sha256 runtime checksums_sha256"

    if "publication_schema" in marker:

        marker_keys += " publication_schema input_certificate_sha256"

    marker = exact(marker, marker_keys)
    result = read_payload(product)

    if not isinstance(result, OceanMeanTrendResult):

        raise ValueError("Intermediate reuse requires scalar ocean-mean exports.")
    spec = result.spec.scientific
    verify_publication_association(completion, marker, spec, True)

    if spec.task_id != task_id:

        raise ValueError("Archival task ID mismatch.")
    task = mapping(read_json(owned_path(root, f"tasks/{task_id}.json")))

    if not isinstance(marker.get("runtime"), dict):

        raise ValueError("Archival completion requires recorded runtime provenance.")

    if (
        marker["spec_sha256"] != payload_digest(result.spec)
        or marker["schema_version"] != result.spec.schema_version
        or marker["checksums_sha256"] != digest_file(product / "checksums.json")
        or completion["scientific_identity"] != task.get("scientific_identity")
        or task.get("scientific_identity") != payload_digest(spec)
    ):

        raise ValueError("Archival scientific identity or inventory mismatch.")
    validate_result(result)
    return product, result


@verification_scope()
def reuse_intermediate(studies: tuple[LoadStudy, ...], exports: Path) -> dict[str, int]:
    """
    Imports matching scalar results, retaining original runtime evidence.
    """

    root = current_revision(exports)
    inventory: dict[str, tuple[Path, str]] = {}
    source_studies = (
        (root,)
        if (root / "study.json").exists()
        else tuple(sorted(path.parent for path in root.glob("*/study.json")))
    )

    if not source_studies:

        raise ValueError("Intermediate export path contains no saved load studies.")

    for source in source_studies:

        if not ocean_mean_exports(source):

            raise ValueError("Intermediate reuse requires scalar ocean-mean studies.")
        metadata = mapping(read_json(source / "study.json"))

        for task_id in strings(metadata.get("requested_task_ids")):

            if not (source / "completions" / f"{task_id}.json").exists():

                continue
            _, result = read_export(source, task_id)
            key = reuse_identity(result.spec.scientific)

            if key in inventory:

                raise ValueError("Intermediate exports contain duplicate scientific selections.")
            inventory[key] = (source, task_id)

    reused = 0

    for study in studies:

        if not ocean_mean_exports(study.root):

            raise ValueError("Intermediate reuse requires scalar target studies.")

        for task_id in study.task_ids:

            with study_lock(study.root, task_id):

                if (study.root / "completions" / f"{task_id}.json").exists():

                    verify_completion(study.root, task_id)
                    continue
                spec = task_spec(study.root, task_id)
                match = inventory.get(reuse_identity(spec))

                if match is None:

                    continue
                import_result(study.root, spec, *match)
                reused += 1

    return {"available": len(inventory), "reused": reused}


def import_result(root: Path, spec: RunSpec, source: Path, source_id: str) -> None:
    """
    Publishes a compatible archive under target ownership with an explicit origin receipt.
    """

    product, result = read_export(source, source_id)
    attempt = root / "attempts" / spec.task_id / uuid4().hex
    receipt: dict[str, Json] = {
        "started_at": now(),
        "source_completion": wire(
            file_ref(source / "completions" / f"{source_id}.json", source, "completion")
        ),
        "source_root": str(source),
        "source_product": str(product),
        "source_marker": read_json(product / "complete.json"),
        "compatibility_sha256": reuse_identity(spec),
    }
    atomic_json(attempt / "request.json", receipt)
    event(attempt, "running")

    try:

        destination = write_result(replace(result, spec=CompactRunSpec(spec)), attempt / "result")
        completion = {
            "task_id": spec.task_id,
            "attempt_id": attempt.name,
            "result": destination.relative_to(root).as_posix(),
            "scientific_identity": payload_digest(spec),
        }
        atomic_json(attempt / "completion.json", completion)
        atomic_json(root / "completions" / f"{spec.task_id}.json", completion)
        event(attempt, "completed")
        verify_completion(root, spec.task_id)

    except BaseException as error:

        event(attempt, "failed", str(error))
        raise
