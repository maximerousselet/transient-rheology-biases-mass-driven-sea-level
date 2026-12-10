"""
Consumes pinned JSON bytes once and publishes exact numerical JSON with a streaming receipt.
"""

import json
from hashlib import sha256
from pathlib import Path

from symbolic_base_models import validate_output_directory
from symbolic_base_models.database import JSONSerialize
from symbolic_base_models.publication import write_chunks

from .model_serialization import model_payload
from .solid_earth_model import SolidEarthNumericalModel
from .study_records import FileRef, Json, owned_path, record, unique_pairs

__all__ = ["read_verified_bytes", "read_verified_object", "write_numerical_model"]


def read_verified_bytes(reference: FileRef, root: Path) -> bytes:
    """
    Checks the exact bytes supplied to a decoder, avoiding a checksum/decode race.
    """

    path = owned_path(root, reference.path)

    if not reference.role.strip() or not reference.citation.strip():

        raise ValueError(f"Blank provenance for {path}.")

    with path.open("rb") as stream:

        content = stream.read(reference.size_bytes + 1)

    if len(content) != reference.size_bytes or sha256(content).hexdigest() != reference.sha256:

        raise ValueError(f"Source hash or size mismatch: {path}.")

    return content


def read_verified_object(reference: FileRef, root: Path) -> dict[str, Json]:
    """
    Decodes one authenticated finite object without reopening its source.
    """

    return record(json.loads(read_verified_bytes(reference, root), object_pairs_hook=unique_pairs))


def write_numerical_model(
    model: SolidEarthNumericalModel, destination: Path, root: Path
) -> FileRef:
    """
    Atomically publishes legacy-compatible JSON and returns its exact-byte checksum receipt.
    """

    validate_output_directory(destination.parent, "alna")
    relative = destination.relative_to(root).as_posix()

    if owned_path(root, relative) != destination:

        raise ValueError("Numerical model publication has an unsafe destination.")

    payload = model_payload(model)
    receipt = write_chunks(
        destination, (text.encode("utf-8") for text in JSONSerialize(indent=4).iterencode(payload))
    )

    return FileRef(
        relative,
        receipt.sha256,
        receipt.size_bytes,
        "completed numerical model",
        "ALNA named study",
        (),
    )
