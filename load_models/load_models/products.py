"""
Publishes immutable versioned run directories and verifies every byte on reload.
"""

import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from symbolic_base_models import validate_output_directory
from symbolic_base_models.frozen_runtime import distribution_version, source_digest, source_files

from .compact import validate_compact
from .contracts import (
    CompactRunResult,
    CompactRunSpec,
    InputProvenance,
    OceanMeanTrendResult,
    RunResult,
    RunSpec,
)
from .execution_spec import encode_spec
from .inputs import verify_source
from .locking import kernel_lock
from .ocean_trends import validate_ocean_trends
from .product_codec import Json, array_digest, decode, disk_writer, encode, verified_disk_reader
from .verification import file_digest

if TYPE_CHECKING:

    from .worker_inputs import VerifiedWorkerInputs

__all__ = [
    "digest_file",
    "payload_digest",
    "runtime_identity",
    "verify_spec",
    "result_directory",
    "write_result",
    "write_verified_result",
    "read_verified_result",
    "PublicationReceipt",
    "PayloadReceipt",
    "read_result",
    "write_payload",
    "read_payload",
    "validate_result",
    "publish_directory",
]


RUNTIME_DISTRIBUTIONS = (
    "load_models",
    "numpy",
    "xarray",
    "scipy",
    "symbolic_base_models",
    "alna",
    "pyGFOToolbox",
    "netCDF4",
)


def digest_file(path: Path) -> str:
    """
    Hashes an explicitly selected file in bounded blocks.
    """

    return file_digest(path)


def payload_digest(value: object) -> str:
    """
    Computes a deterministic identity including array dtype, shape and contents.
    """

    encoded = json.dumps(encode(value, array_digest), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def runtime_identity() -> dict[str, str]:
    """
    Pins interpreter, numerical distributions and participating local source trees.
    """

    result = {"python": sys.version, "product_schema": "1"}

    for name in RUNTIME_DISTRIBUTIONS:

        result[name] = distribution_version(name)

    workspace = Path(__file__).resolve().parents[2]

    for name in ("load_models", "symbolic_base_models", "alna", "pygfotoolbox"):

        directory = workspace / name
        digest = hashlib.sha256()

        for path in source_files(directory) or tuple(sorted(directory.rglob("*.py"))):

            if any(part in ("build", ".venv", "__pycache__") for part in path.parts):

                continue

            digest.update(str(path.relative_to(directory)).encode())
            digest.update(bytes.fromhex(source_digest(path) or digest_file(path)))

        result[f"source:{name}"] = digest.hexdigest()

    return result


def verify_spec(spec: RunSpec | CompactRunSpec) -> None:
    """
    Validates task path safety and rehashes every declared provenance, including references.
    """

    if isinstance(spec, CompactRunSpec):

        if spec.schema_version != 2 or spec.packed_layout != "cs-square-v1":

            raise ValueError("Unsupported compact product schema or layout.")

        verify_spec(spec.scientific)
        return

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", spec.task_id):

        raise ValueError("Task IDs require a safe alphanumeric initial and at most 96 characters.")

    if spec.schema_version != 1 or spec.mode not in ("trend", "monthly"):

        raise ValueError("Unsupported run schema or load mode.")

    seen: set[InputProvenance] = set()

    def visit(value: object) -> None:
        """
        Visits immutable contract fields without touching unrelated directories.
        """

        if isinstance(value, InputProvenance):

            if not value.path.is_absolute():

                raise ValueError("Frozen source paths must be absolute.")

            if value not in seen:

                verify_source(value)
                seen.add(value)

        elif is_dataclass(value) and not isinstance(value, type):

            for field in fields(value):

                visit(getattr(value, field.name))

        elif isinstance(value, tuple):

            for item in value:

                visit(item)

    visit(spec)


def result_directory(spec: RunSpec | CompactRunSpec, run_root: Path) -> Path:
    """
    Locates a task beneath the reserved hierarchy without touching existing trend products.
    """

    scientific = spec.scientific if isinstance(spec, CompactRunSpec) else spec

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", scientific.task_id):

        raise ValueError("Unsafe task ID.")

    validate_output_directory(run_root, "load_models")
    identity = payload_digest((spec, runtime_identity()))
    return (
        run_root
        / "1_centenial_solutions"
        / "4_corrected_from_leakage"
        / "runs"
        / f"{scientific.task_id}-{identity}"
    )


@dataclass(frozen=True)
class PayloadReceipt:
    """
    Binds a fresh payload inventory to the bytes serialized by this operation.
    """

    checksums_sha256: str
    inventory: tuple[tuple[str, str], ...]


def write_payload(value: object, directory: Path) -> PayloadReceipt:
    """
    Hashes serialization bytes as they are written, without a sidecar reread or success marker.
    """

    inventory: dict[str, str] = {}
    encoded = encode(value, disk_writer(directory / "arrays", inventory))
    payload = json.dumps(encoded, sort_keys=True).encode("utf-8")
    (directory / "payload.json").write_bytes(payload)
    inventory["payload.json"] = hashlib.sha256(payload).hexdigest()
    checksums = json.dumps(inventory, sort_keys=True).encode("utf-8")
    (directory / "checksums.json").write_bytes(checksums)
    return PayloadReceipt(hashlib.sha256(checksums).hexdigest(), tuple(sorted(inventory.items())))


def read_payload(directory: Path) -> object:
    """
    Verifies the complete inventory and combines selected sidecar checksum and decoding reads.
    """

    paths = tuple(directory.rglob("*"))

    if directory.is_symlink() or any(path.is_symlink() for path in paths):

        raise ValueError("Product directories cannot contain symlinks.")

    inventory: object = json.loads((directory / "checksums.json").read_bytes())
    actual = {
        str(path.relative_to(directory))
        for path in paths
        if path.is_file()
        and str(path.relative_to(directory)) not in ("checksums.json", "complete.json")
    }

    if (
        not isinstance(inventory, dict)
        or set(inventory) != actual
        or any(
            not isinstance(name, str) or not isinstance(digest, str)
            for name, digest in inventory.items()
        )
    ):

        raise ValueError("Product inventory differs from its manifest.")

    payload = (directory / "payload.json").read_bytes()

    if hashlib.sha256(payload).hexdigest() != inventory.get("payload.json"):

        raise ValueError("Product checksum mismatch: payload.json.")

    value: Json = json.loads(payload)
    selected: set[str] = set()
    reader = verified_disk_reader(directory / "arrays", inventory)

    def read(name: str) -> np.ndarray:
        """
        Tracks sidecars consumed by the decoder for complete inventory assurance.
        """

        selected.add(f"arrays/{name}")
        return reader(name)

    result = decode(value, read)

    for name in set(inventory) - selected - {"payload.json"}:

        if digest_file(directory / name) != inventory[name]:

            raise ValueError(f"Product checksum mismatch: {name}.")

    return result


def validate_result(
    result: RunResult | CompactRunResult | OceanMeanTrendResult,
) -> None:
    """
    Rejects incomplete stages and inconsistent convergence or capped-result status.
    """

    if isinstance(result, CompactRunResult):

        validate_compact(result)
        return

    if isinstance(result, OceanMeanTrendResult):

        validate_ocean_trends(result)

    else:

        names = tuple(stage.stage for stage in result.stages)
        required = ("pole_tide", "reestimation", "degree_one", "leakage")

        if names not in (required, ("history", *required)):

            raise ValueError("A successful run requires all stages in the frozen processing order.")

    report = result.normalization

    if (
        not report.steps
        or report.reason not in ("converged", "trial_limit")
        or report.converged != (report.reason == "converged")
    ):

        raise ValueError("An unconverged run requires explicit trial-limit status.")

    policy = (
        result.spec.scientific if isinstance(result, OceanMeanTrendResult) else result.spec
    ).settings.normalization

    if not 0 < policy.tolerance_mm_per_year <= 0.001 or len(report.steps) > policy.max_trials:

        raise ValueError("Successful products require the approved normalization bounds.")

    if not np.isfinite(report.target_mm_per_year) or report.target_mm_per_year == 0:

        raise ValueError("Normalization target must be finite and nonzero.")

    for trial, step in enumerate(report.steps, 1):

        if (
            step.trial != trial
            or not np.isfinite(step.denominator)
            or step.denominator <= 0
            or not np.isfinite(step.processed_trend_mm_per_year)
            or step.residual_mm_per_year
            != step.processed_trend_mm_per_year - report.target_mm_per_year
        ):

            raise ValueError("Normalization history is inconsistent or invalid.")

    if report.converged != (
        abs(report.steps[-1].residual_mm_per_year) <= policy.tolerance_mm_per_year
    ):

        raise ValueError("Normalization convergence label disagrees with the configured tolerance.")

    if not report.converged and (
        not 1 <= policy.max_trials <= 3
        or len(report.steps) != policy.max_trials
        or report.steps[-1].processed_trend_mm_per_year / report.target_mm_per_year <= 0
    ):

        raise ValueError("Nonconverged products require a valid completed trial cap.")


def publish_directory(temporary: Path, destination: Path) -> None:
    """
    Flushes owned output files and atomically publishes their prepared directory.
    """

    for path in temporary.rglob("*"):

        if path.is_file():

            with path.open("rb") as stream:

                os.fsync(stream.fileno())

    temporary.rename(destination)


def write_result(
    result: RunResult | CompactRunResult | OceanMeanTrendResult, run_root: Path
) -> Path:
    """
    Publishes once under an exclusive directory lock; never replaces existing products.
    """

    return publish_result(result, run_root).path


@dataclass(frozen=True)
class PublicationReceipt:
    """
    Attests fresh publication without independently reopening published scientific arrays.
    """

    path: Path
    spec_sha256: str
    runtime_sha256: str
    checksums_sha256: str
    certificate_sha256: str | None


def write_verified_result(
    result: RunResult | CompactRunResult | OceanMeanTrendResult,
    run_root: Path,
    verified: "VerifiedWorkerInputs",
) -> PublicationReceipt:
    """
    Publishes a certified result without reopening provenance-only sources.
    """

    binding = verified.publication_binding()

    if (
        binding["spec_sha256"] != payload_digest(result.spec)
        or binding["runtime"] != runtime_identity()
    ):

        raise ValueError("Verified inputs do not bind this result and runtime.")

    return publish_result(result, run_root, binding["certificate_sha256"])


def publish_result(
    result: RunResult | CompactRunResult | OceanMeanTrendResult,
    run_root: Path,
    certificate_sha256: str | None = None,
) -> PublicationReceipt:
    """
    Owns the common locked, atomic publication path for strict and certified callers.
    """

    scientific = (
        result.spec.scientific
        if isinstance(result, (CompactRunResult, OceanMeanTrendResult))
        else result.spec
    )
    initial_runtime = runtime_identity()

    if certificate_sha256 is None:

        verify_spec(result.spec)

    validate_result(result)
    destination = result_directory(result.spec, run_root)

    if certificate_sha256 is not None:

        publication_identity = payload_digest(
            (certificate_sha256, isinstance(result, OceanMeanTrendResult))
        )
        destination = destination.with_name(f"{destination.name}-{publication_identity}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None

    with kernel_lock(destination.with_name(destination.name + ".publish.lock")):

        try:

            if destination.exists():

                raise FileExistsError(f"Run directory already exists: {destination}.")

            temporary = Path(
                mkdtemp(
                    prefix=f".{scientific.task_id}-",
                    suffix=".partial",
                    dir=destination.parent,
                )
            )
            receipt = write_payload(result, temporary)

            if certificate_sha256 is None:

                verify_spec(result.spec)

            if runtime_identity() != initial_runtime:

                raise ValueError("Runtime implementation changed during serialization.")

            marker = {
                "schema_version": result.spec.schema_version,
                "spec_sha256": payload_digest(result.spec),
                "runtime": initial_runtime,
                "checksums_sha256": receipt.checksums_sha256,
            }

            if certificate_sha256 is not None:

                marker["publication_schema"] = "load.certified-publication/v1"
                marker["input_certificate_sha256"] = certificate_sha256

            (temporary / "complete.json").write_text(
                json.dumps(marker, sort_keys=True), encoding="utf-8"
            )

            publish_directory(temporary, destination)
            temporary = None

        finally:

            if temporary is not None:

                shutil.rmtree(temporary)

    return PublicationReceipt(
        destination,
        payload_digest(result.spec),
        payload_digest(initial_runtime),
        receipt.checksums_sha256,
        certificate_sha256,
    )


@overload
def read_result(run_directory: Path, expected: RunSpec) -> RunResult: ...


@overload
def read_result(
    run_directory: Path,
    expected: CompactRunSpec,
    *,
    ocean_mean_trends_only: Literal[False] = False,
) -> CompactRunResult: ...


@overload
def read_result(
    run_directory: Path,
    expected: CompactRunSpec,
    *,
    ocean_mean_trends_only: Literal[True],
) -> OceanMeanTrendResult: ...


@overload
def read_result(
    run_directory: Path, expected: CompactRunSpec, *, ocean_mean_trends_only: bool
) -> CompactRunResult | OceanMeanTrendResult: ...


def read_result(
    run_directory: Path,
    expected: RunSpec | CompactRunSpec,
    *,
    ocean_mean_trends_only: bool = False,
) -> RunResult | CompactRunResult | OceanMeanTrendResult:
    """
    Requires matching configuration, runtime, source bytes, inventory and successful termination.
    """

    return read_bound_result(run_directory, expected, ocean_mean_trends_only=ocean_mean_trends_only)


def read_verified_result(
    run_directory: Path,
    verified: "VerifiedWorkerInputs",
    *,
    ocean_mean_trends_only: bool = False,
) -> CompactRunResult | OceanMeanTrendResult:
    """
    Independently audits published bytes against an explicitly verified numerical certificate.
    """

    binding = verified.publication_binding()

    if binding["runtime"] != runtime_identity():

        raise ValueError("Verified input runtime differs from this reader.")

    result = read_bound_result(
        run_directory,
        CompactRunSpec(verified.spec),
        ocean_mean_trends_only=ocean_mean_trends_only,
        certificate_sha256=binding["certificate_sha256"],
    )

    if not isinstance(result, (CompactRunResult, OceanMeanTrendResult)):

        raise ValueError("Certified result must use the compact scientific schema.")

    return result


def read_bound_result(
    run_directory: Path,
    expected: RunSpec | CompactRunSpec,
    *,
    ocean_mean_trends_only: bool = False,
    certificate_sha256: str | None = None,
) -> RunResult | CompactRunResult | OceanMeanTrendResult:
    """
    Shares independent output verification while preserving distinct input assurance contracts.
    """

    directory = run_directory

    if directory.is_symlink() or (directory / "complete.json").is_symlink():

        raise ValueError("Product directories cannot contain symlinks.")

    if certificate_sha256 is None:

        verify_spec(expected)
    marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    expected_marker = {
        "schema_version": expected.schema_version,
        "spec_sha256": payload_digest(expected),
        "runtime": runtime_identity(),
        "checksums_sha256": digest_file(directory / "checksums.json"),
    }

    if certificate_sha256 is not None:

        expected_marker["publication_schema"] = "load.certified-publication/v1"
        expected_marker["input_certificate_sha256"] = certificate_sha256

    if marker != expected_marker:

        raise ValueError("Completed product identity, runtime or inventory does not match.")

    result = read_payload(directory)

    result_type = (
        OceanMeanTrendResult
        if ocean_mean_trends_only
        else CompactRunResult if isinstance(expected, CompactRunSpec) else RunResult
    )

    if not isinstance(
        result, (RunResult, CompactRunResult, OceanMeanTrendResult)
    ) or not isinstance(result, result_type):

        raise ValueError("Stored result schema does not match the expected RunSpec.")

    if payload_digest(result.spec) != payload_digest(expected):

        raise ValueError("Stored result does not match the expected RunSpec.")

    validate_result(result)
    return result


def verify_publication_association(
    completion: Mapping[str, object], marker: Mapping[str, object], spec: RunSpec, scalar: bool
) -> None:
    """
    Checks portable certified associations without reopening original or prepared input paths.
    """

    schema = marker.get("publication_schema")

    if schema is None:

        if completion.get("schema") == "load.study.certified-completion/v1":

            raise ValueError("Certified completion requires its certificate-bound publication.")

        return

    certificate = completion.get("certificate")

    if (
        schema != "load.certified-publication/v1"
        or completion.get("schema") != "load.study.certified-completion/v1"
        or not isinstance(certificate, dict)
    ):

        raise ValueError("Unsupported certified archival association.")

    if (
        certificate.get("sha256") != marker.get("input_certificate_sha256")
        or completion.get("ocean_mean_trends_only") is not scalar
        or completion.get("spec") not in (encode_spec(spec), encode(spec, array_digest))
    ):

        raise ValueError("Certified archival input/specification/export association differs.")
