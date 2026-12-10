"""
Validates versioned study records and publishes owned immutable metadata.
"""

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints
from uuid import uuid4

from .contracts import InputProvenance
from .inputs import verify_source
from .locking import kernel_lock
from .products import digest_file
from .response_io import unique_json_object

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]


__all__ = [
    "canonical",
    "json_value",
    "read_json",
    "mapping",
    "exact",
    "strings",
    "digest",
    "identity",
    "wire",
    "decode_value",
    "decode_tuple",
    "decode_scalar",
    "decode",
    "owned_path",
    "FileLocation",
    "FileRef",
    "file_ref",
    "atomic_json",
    "study_lock",
    "now",
    "LoadStudy",
    "StudyStatus",
]


def canonical(value: object) -> bytes:
    """
    Serializes canonical finite JSON with stable object ordering.
    """

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def json_value(value: object) -> Json:
    """
    Validates recursive finite JSON without accepting arbitrary Python objects.
    """

    if value is None or isinstance(value, (str, bool, int)):

        return value

    if isinstance(value, float) and math.isfinite(value):

        return 0.0 if value == 0 else value

    if isinstance(value, list):

        return [json_value(item) for item in value]

    if isinstance(value, dict) and all(isinstance(key, str) for key in value):

        return {key: json_value(item) for key, item in value.items()}

    raise ValueError("Expected finite JSON values.")


def read_json(path: Path) -> Json:
    """
    Rejects duplicate keys and nonfinite values with source-path context.
    """

    try:

        return json_value(json.loads(path.read_bytes(), object_pairs_hook=unique_json_object))

    except (ValueError, TypeError) as error:

        raise ValueError(f"{path}: {error}.") from error


def mapping(value: Json) -> dict[str, Json]:
    """
    Requires a JSON object at an external boundary.
    """

    if not isinstance(value, dict):

        raise ValueError("Expected a JSON object.")

    return value


def exact(value: Json, keys: str, schema: str | None = None) -> dict[str, Json]:
    """
    Requires exactly the declared fields and optional version.
    """

    result = mapping(value)

    if set(result) != set(keys.split()) or (schema is not None and result.get("schema") != schema):

        raise ValueError(f"Unexpected fields or schema: expected {schema or keys}.")

    return result


def strings(value: Json) -> tuple[str, ...]:
    """
    Requires a nonempty unique ordered string inventory.
    """

    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):

        raise ValueError("Expected a nonempty string inventory.")

    result = tuple(item for item in value if isinstance(item, str))

    if len(set(result)) != len(result):

        raise ValueError("Duplicate inventory values.")

    return result


def digest(value: object) -> str:
    """
    Hashes canonical scientific JSON.
    """

    return hashlib.sha256(canonical(value)).hexdigest()


def identity(value: Json) -> Json:
    """
    Excludes source paths and normalizes zero from portable scientific identities.
    """

    if isinstance(value, dict):

        return {key: identity(item) for key, item in value.items() if key != "path"}

    if isinstance(value, list):

        return [identity(item) for item in value]

    return json_value(value)


def wire(value: object) -> dict[str, Json]:
    """
    Converts a dataclass to normalized JSON for identity and persistence.
    """

    if not is_dataclass(value) or isinstance(value, type):

        raise TypeError("Expected a dataclass instance.")

    return mapping(json_value(json.loads(canonical(asdict(value)))))


def decode_value(annotation: object, value: Json, field: str) -> object:
    """
    Decodes the closed dataclass, tuple, literal and scalar vocabulary of study records.
    """

    origin, arguments = get_origin(annotation), get_args(annotation)

    if origin in (UnionType, Union):

        for alternative in arguments:

            try:

                return decode_value(alternative, value, field)

            except ValueError:

                continue

        raise ValueError(f"{field}: value matches no allowed type.")

    if origin is Literal:

        if any(type(value) is type(item) and value == item for item in arguments):

            return value

    elif origin is tuple and isinstance(value, list):

        return decode_tuple(arguments, value, field)

    elif isinstance(annotation, type) and is_dataclass(annotation):

        return decode(annotation, value, field)

    else:

        return decode_scalar(annotation, value, field)

    raise ValueError(f"{field}: invalid value for {annotation}.")


def decode_tuple(
    arguments: tuple[object, ...], value: list[Json], field: str
) -> tuple[object, ...]:
    """
    Restores ordered tuples with exact fixed lengths or homogeneous members.
    """

    if len(arguments) == 2 and arguments[1] is Ellipsis:

        return tuple(decode_value(arguments[0], item, field) for item in value)

    if len(value) != len(arguments):

        raise ValueError(f"{field}: tuple length mismatch.")

    return tuple(
        decode_value(kind, item, field) for kind, item in zip(arguments, value, strict=True)
    )


def decode_scalar(annotation: object, value: Json, field: str) -> Json:
    """
    Checks scalar types without accepting bool as an integer or float.
    """

    if annotation is float and isinstance(value, (int, float)) and not isinstance(value, bool):

        return float(value)

    if value is None and annotation in (None, type(None)):

        return None

    if (
        annotation in (str, bool, int)
        and isinstance(value, annotation)
        and (annotation is not int or not isinstance(value, bool))
    ):

        return value

    raise ValueError(f"{field}: invalid scalar value for {annotation}.")


def decode[T](record_type: type[T], value: Json, field: str = "record") -> T:
    """
    Constructs typed frozen records only after checking all fields recursively.
    """

    if not is_dataclass(record_type):

        raise TypeError("Decoder requires a dataclass type.")

    content = exact(value, " ".join(item.name for item in fields(record_type)))
    annotations = get_type_hints(record_type)
    arguments = {
        key: decode_value(annotations[key], item, f"{field}.{key}") for key, item in content.items()
    }
    return record_type(**arguments)


def owned_path(root: Path, relative: str) -> Path:
    """
    Rejects traversal, ambiguous separators and symlink escapes from an owned root.
    """

    if (
        not relative
        or "\\" in relative
        or PurePosixPath(relative).is_absolute()
        or any(part in ("", ".", "..") for part in relative.split("/"))
    ):

        raise ValueError(f"Unsafe owned path: {relative}.")

    path = root / relative

    if not path.resolve().is_relative_to(root.resolve()):

        raise ValueError(f"Owned path escapes study: {relative}.")

    return path


@dataclass(frozen=True)
class FileLocation:
    """
    Locates content-addressed file bytes independently of their interpretation.
    """

    path: str
    sha256: str


@dataclass(frozen=True)
class FileRef(FileLocation):
    """
    Pins file bytes and their interpretation independently of their location.
    """

    size_bytes: int
    role: str
    citation: str
    transformations: tuple[str, ...]

    def __post_init__(self) -> None:
        """
        Rejects invalid hashes, sizes and blank provenance.
        """

        if (
            re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None
            or self.size_bytes < 0
            or not self.path.strip()
            or not self.role.strip()
            or not self.citation.strip()
        ):

            raise ValueError("Invalid file identity or blank provenance.")

    def unverified_source(self) -> InputProvenance:
        """
        Decodes absolute provenance for a reader that authenticates its consumed bytes.
        """

        if not Path(self.path).is_absolute():

            raise ValueError("Unverified consumption references require absolute paths.")

        return InputProvenance(
            Path(self.path),
            self.sha256,
            self.size_bytes,
            self.role,
            self.citation,
            self.transformations,
        )

    def source(self, root: Path, owned: bool = False, role: str | None = None) -> InputProvenance:
        """
        Resolves and rehashes bytes before returning a target-bound provenance.
        """

        path = owned_path(root, self.path) if owned else (root / self.path).resolve()
        result = InputProvenance(
            path.resolve(),
            self.sha256,
            self.size_bytes,
            role or self.role,
            self.citation,
            self.transformations,
        )
        verify_source(result)
        return result


def file_ref(path: Path, root: Path, role: str) -> FileRef:
    """
    Pins an owned artifact after publication.
    """

    return FileRef(
        path.relative_to(root).as_posix(),
        digest_file(path),
        path.stat().st_size,
        role,
        "Load study preparation",
        (),
    )


def atomic_json(path: Path, value: object, replace: bool = False) -> None:
    """
    Publishes fsynced metadata while the caller holds the appropriate study lock.
    """

    content = canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not replace:

        if path.read_bytes() != content:

            raise ValueError(f"Refusing to replace immutable record: {path}.")

        return

    temporary = path.with_name(f".{path.name}.{uuid4()}.tmp")

    try:

        with temporary.open("xb") as stream:

            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)

        try:

            os.fsync(descriptor)

        finally:

            os.close(descriptor)

    finally:

        temporary.unlink(missing_ok=True)


@contextmanager
def study_lock(root: Path, name: str) -> Iterator[None]:
    """
    Holds a nonblocking kernel lock throughout ownership without unlinking it.
    """

    path = owned_path(root, f"locks/{name}.lock")

    with kernel_lock(path):

        yield


def now() -> str:
    """
    Returns an explicit UTC timestamp.
    """

    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class LoadStudy:
    """
    Binds a named recipe and logical ordering to target-machine execution manifests.
    """

    root: Path
    recipe_sha256: str
    task_ids: tuple[str, ...]
    manifests: tuple[Path, ...]


@dataclass(frozen=True)
class StudyStatus:
    """
    Reports ordered authoritative task states and all retained attempt measurements.
    """

    schema: str
    recipe_sha256: str
    state: str
    tasks: tuple[dict[str, Json], ...]
    pending_errors: tuple[dict[str, str], ...]
    completion_paths: tuple[FileRef, ...]
    measurements: dict[str, Json]
