"""
Defines strict study wire records and durable, owned JSON storage.
"""

import fcntl
import json
import os
import platform
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath
from threading import current_thread, main_thread
from types import FrameType
from typing import Annotated, Literal, NoReturn
from uuid import uuid4

from pydantic import ConfigDict, Field, TypeAdapter
from pydantic.dataclasses import dataclass

import symbolic_base_models
from symbolic_base_models.frozen_runtime import distribution_version, source_digest, source_files

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
NAME = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
DIGEST = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
POSITIVE = Annotated[float, Field(gt=0, allow_inf_nan=False)]
CONFIG = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


@dataclass(frozen=True, config=CONFIG)
class FileRef:
    """
    Pins source bytes and their declared interpretation.
    """

    path: str
    sha256: DIGEST
    size_bytes: Annotated[int, Field(ge=0)]
    role: Annotated[str, Field(min_length=1)]
    citation: Annotated[str, Field(min_length=1)]
    transformations: tuple[str, ...]


@dataclass(frozen=True, config=CONFIG)
class Profiles:
    """
    Pins all four explicit component profiles.
    """

    elastic: FileRef
    viscous: FileRef
    transient: FileRef
    attenuation: FileRef


@dataclass(frozen=True, config=CONFIG)
class Structure:
    """
    Selects dynamics and optional explicit core boundaries.
    """

    dynamic_term: bool
    i_layer_icb: Annotated[int, Field(ge=0)] | None
    i_layer_cmb: Annotated[int, Field(ge=0)] | None


@dataclass(frozen=True, config=CONFIG)
class Model:
    """
    Specifies dimensional scaling and elastic structure choices.
    """

    radius_unit_m: POSITIVE
    optional_crust_values: bool
    structure: Structure


@dataclass(frozen=True, config=CONFIG)
class Components:
    """
    Selects rheology without inheriting launcher defaults.
    """

    viscous_component: bool
    transient_component: bool
    use_adimensionalization_tau_0: bool = False


@dataclass(frozen=True, config=CONFIG)
class Parameter:
    """
    Holds an explicit physical coefficient in SI units.
    """

    symbol: str
    value: Annotated[float, Field(allow_inf_nan=False)]
    unit: str


@dataclass(frozen=True, config=CONFIG)
class Integration:
    """
    Freezes integration settings with tides and derivatives disabled.
    """

    minimal_radius_m: POSITIVE
    high_degrees_radius_sensibility: Annotated[float, Field(gt=0, lt=1)]
    minimal_layer_radius_factor: POSITIVE
    atol: POSITIVE
    rtol: POSITIVE
    compute_tides: Literal[False]
    compute_partials: Literal[False]

    def __post_init__(self) -> None:
        """
        Rejects integer aliases of false at the wire boundary.
        """

        if self.compute_tides is not False or self.compute_partials is not False:

            raise ValueError("compute_tides and compute_partials must be false.")


@dataclass(frozen=True, config=CONFIG)
class ElasticRecipe:
    """
    Declares a named elastic control.
    """

    name: NAME
    parameters: tuple[Parameter, ...]
    profiles: Profiles | None = None
    model: Model | None = None


@dataclass(frozen=True, config=CONFIG)
class Rheology:
    """
    Declares one complete scientific selection and its control.
    """

    name: NAME
    components: Components
    parameters: tuple[Parameter, ...]
    elastic_reference: NAME
    profiles: Profiles | None = None
    model: Model | None = None


@dataclass(frozen=True, config=CONFIG)
class RecipeIdentity:
    """
    Identifies the versioned named study.
    """

    schema: Literal["alna.study.recipe/v1"]
    study: NAME


@dataclass(frozen=True, config=CONFIG)
class AlnaRecipe(RecipeIdentity):
    """
    Carries a validated, explicit Love-number study recipe.
    """

    profiles: Profiles
    model: Model
    integration: Integration
    periods_years: dict[str, tuple[POSITIVE, ...]]
    rheologies: tuple[Rheology, ...]
    elastic_references: tuple[ElasticRecipe, ...]

    def __post_init__(self) -> None:
        """
        Validates inventory, associations and explicit sampled-degree coverage.
        """

        degrees = tuple(self.periods_years)

        if not {"1", "2"}.issubset(degrees) or any(
            not degree.isdecimal() or int(degree) < 1 or str(int(degree)) != degree
            for degree in degrees
        ):

            raise ValueError("periods_years requires canonical positive degrees including 1 and 2.")

        for degree, periods in self.periods_years.items():

            if not periods or any(left >= right for left, right in zip(periods, periods[1:])):

                raise ValueError(f"periods_years.{degree} must strictly increase.")

        if not self.rheologies or not self.elastic_references:

            raise ValueError("Both rheologies and elastic_references must be nonempty.")

        rows = (*self.elastic_references, *self.rheologies)
        names = [row.name for row in rows]

        if len(set(names)) != len(names):

            raise ValueError("Reference and rheology names must be unique.")

        references = {row.name for row in self.elastic_references}

        for row in rows:

            symbols = [parameter.symbol for parameter in row.parameters]

            if len(set(symbols)) != len(symbols):

                raise ValueError(f"Duplicate parameters in {row.name}.")

        for row in self.rheologies:

            if row.elastic_reference not in references:

                raise ValueError(f"Missing elastic_reference for {row.name}.")

            if (row.components.viscous_component or row.components.transient_component) and any(
                len(periods) < 2 for periods in self.periods_years.values()
            ):

                raise ValueError("Nonelastic periods require at least two samples per degree.")


RECIPE = TypeAdapter(AlnaRecipe)
JSON_VALUE = TypeAdapter(Json)


def unique_pairs(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    """
    Rejects duplicate JSON object keys before typed decoding.
    """

    result: dict[str, Json] = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(f"Duplicate JSON key: {key}.")

        result[key] = value

    return result


def read_json(path: Path) -> Json:
    """
    Reads finite JSON and annotates decoder errors with the input path.
    """

    try:

        return JSON_VALUE.validate_python(
            json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
        )

    except (ValueError, TypeError) as error:

        raise ValueError(f"{path}: {error}.") from error


def canonical(value: object) -> bytes:
    """
    Serializes normalized scientific JSON without incidental whitespace.
    """

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def digest(value: object) -> str:
    """
    Hashes canonical identity bytes.
    """

    return sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    """
    Hashes source bytes in bounded blocks.
    """

    result = sha256()

    with path.open("rb") as stream:

        while block := stream.read(1024 * 1024):

            result.update(block)

    return result.hexdigest()


def identity(value: Json) -> Json:
    """
    Removes source paths, normalizes negative zero, and omits the default reference-time flag.
    """

    if isinstance(value, dict):

        return {
            key: identity(item)
            for key, item in value.items()
            if key != "path" and not (key == "use_adimensionalization_tau_0" and item is False)
        }

    if isinstance(value, list):

        return [identity(item) for item in value]

    if isinstance(value, float) and value == 0:

        return 0.0

    return value


def record(value: object) -> dict[str, Json]:
    """
    Validates a dataclass or decoded object as a JSON object.
    """

    normalized = JSON_VALUE.validate_json(canonical(value))

    if not isinstance(normalized, dict):

        raise ValueError("Expected a JSON object.")

    return normalized


def owned_path(root: Path, relative: str) -> Path:
    """
    Rejects unsafe and symlink-escaping collection paths.
    """

    parts = relative.split("/")

    if (
        not relative
        or "\\" in relative
        or PurePosixPath(relative).is_absolute()
        or any(part in ("", ".", "..") for part in parts)
    ):

        raise ValueError(f"Unsafe owned path: {relative}.")

    path = root.joinpath(*parts)

    if not path.resolve().is_relative_to(root.resolve()):

        raise ValueError(f"Owned path escapes study: {relative}.")

    return path


def verify_file(reference: FileRef, root: Path, owned: bool = True) -> Path:
    """
    Verifies pinned bytes before decoding or computing.
    """

    path = owned_path(root, reference.path) if owned else (root / reference.path).resolve()

    if not reference.role.strip() or not reference.citation.strip():

        raise ValueError(f"Blank provenance for {path}.")

    if not path.is_file() or path.stat().st_size != reference.size_bytes:

        raise ValueError(f"Missing file or size mismatch: {path}.")

    if file_hash(path) != reference.sha256:

        raise ValueError(f"Source hash mismatch: {path}.")

    return path


def file_ref(path: Path, root: Path, role: str) -> FileRef:
    """
    Pins a newly owned artifact.
    """

    return FileRef(
        path.relative_to(root).as_posix(),
        file_hash(path),
        path.stat().st_size,
        role,
        "ALNA named study",
        (),
    )


def atomic_json(path: Path, value: object, replace: bool = False) -> None:
    """
    Publishes fsynced JSON atomically while the caller holds the owning lock.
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
        directory = os.open(path.parent, os.O_RDONLY)

        try:

            os.fsync(directory)

        finally:

            os.close(directory)

    finally:

        temporary.unlink(missing_ok=True)


@contextmanager
def study_lock(root: Path, name: str, blocking: bool = True) -> Iterator[None]:
    """
    Holds a persistent advisory lock without PID-based reclamation or unlinking.
    """

    path = owned_path(root, f"locks/{name}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a+b") as stream:

        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))

        try:

            yield

        finally:

            fcntl.flock(stream, fcntl.LOCK_UN)


def now() -> str:
    """
    Returns an explicit UTC event timestamp.
    """

    return datetime.now(timezone.utc).isoformat()


def decode_record[T](path: Path, adapter: TypeAdapter[T]) -> T:
    """
    Applies strict dataclass JSON decoding after duplicate-key checks.
    """

    try:

        return adapter.validate_json(canonical(read_json(path)))

    except ValueError as error:

        raise ValueError(f"{path}: {error}.") from error


def dataclass_record(value: AlnaRecipe | FileRef) -> dict[str, Json]:
    """
    Converts a public record to normalized JSON.
    """

    return record(asdict(value))


def runtime_identity() -> dict[str, Json]:
    """
    Pins the current interpreter and all ALNA/base implementation bytes for execution binding.
    """

    sources = [Path(__file__).parent, Path(symbolic_base_models.__file__).parent]
    distributions = {}

    for name in ("alna", "symbolic_base_models", "numpy", "scipy", "sympy", "pydantic"):

        distributions[name] = distribution_version(name)

    return {
        "distributions": distributions,
        "python": sys.version,
        "executable": str(Path(sys.executable).absolute()),
        "platform": platform.platform(),
        "sources": {
            str(path.absolute()): source_digest(path) or file_hash(path)
            for source in sources
            for path in (
                source_files(source, recursive=False) or tuple(sorted(source.glob("*.py")))
            )
        },
    }


@contextmanager
def interruption_guard() -> Iterator[None]:
    """
    Converts SIGTERM to a recorded interruption while preserving the caller's signal handler.
    """

    if current_thread() is not main_thread():

        yield
        return

    def terminated(signum: int, unused_frame: FrameType | None) -> NoReturn:
        """
        Unwinds worker publication and releases its advisory lock on termination.
        """

        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminated)

    try:

        yield

    finally:

        signal.signal(signal.SIGTERM, previous)
