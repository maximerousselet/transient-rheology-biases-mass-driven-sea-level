"""
Publishes and independently audits explicitly certified load attempts.
"""

import signal
import time
from pathlib import Path

from symbolic_base_models.execution import ExecutionRequest

from . import jobs
from .contracts import BatchPolicy, InputProvenance, RunSpec
from .execution_spec import decode_spec
from .products import payload_digest, read_verified_result, verify_spec, write_verified_result
from .study_attempts import event, terminated, write_measurements
from .study_records import FileRef, Json, atomic_json, decode, exact, mapping, owned_path, read_json
from .worker_inputs import VerifiedWorkerInputs, load_verified_inputs

__all__ = [
    "unchecked_source",
    "decode_spec",
    "verify_completion",
    "compute_attempt",
    "ocean_mean_exports",
]
COMPLETION = "load.study.certified-completion/v1"


def ocean_mean_exports(root: Path) -> bool:
    """
    Reads the immutable study export policy, preserving full products for legacy studies.
    """

    path = root / "export-policy.json"

    if not path.exists():

        return False
    record = exact(read_json(path), "schema ocean_mean_trends_only", "load.export-policy/v1")

    if record["ocean_mean_trends_only"] is not True:

        raise ValueError("Unsupported study export policy.")
    return True


def unchecked_source(value: Json) -> InputProvenance:
    """
    Decodes a reference whose bytes will be authenticated by the consuming reader.
    """

    reference = decode(FileRef, value)
    return reference.unverified_source()


def verify_completion(
    root: Path,
    task_id: str,
    spec: RunSpec | None = None,
    *,
    deep: bool = True,
    certificate_sha256: str | None = None,
) -> Path:
    """
    Audits certified completion associations and payload bytes; deep mode also checks originals.
    """

    completion = exact(
        read_json(owned_path(root, f"completions/{task_id}.json")),
        "schema task_id attempt_id result scientific_identity certificate "
        "ocean_mean_trends_only spec",
        COMPLETION,
    )

    if (
        certificate_sha256 is not None
        and decode(FileRef, completion["certificate"]).sha256 != certificate_sha256
    ):

        raise ValueError("Completed result belongs to a different numerical certificate.")

    attempt_id = completion["attempt_id"]

    if completion["task_id"] != task_id or not isinstance(attempt_id, str):

        raise ValueError("Certified completion has the wrong task/attempt association.")

    attempt = owned_path(root, f"attempts/{task_id}/{attempt_id}")
    product = owned_path(root, str(completion["result"]))

    if completion != read_json(attempt / "completion.json") or not product.is_relative_to(
        attempt / "result"
    ):

        raise ValueError("Certified completion differs from its immutable attempt evidence.")

    scientific = decode_spec(completion["spec"]) if spec is None else spec
    task = mapping(read_json(owned_path(root, f"tasks/{task_id}.json")))

    if task["scientific_identity"] != payload_digest(scientific) or scientific.task_id != task_id:

        raise ValueError("Certified specification differs from its original study task.")

    if completion["scientific_identity"] != payload_digest(scientific):

        raise ValueError("Certified completion has a different scientific specification.")

    if deep:

        verify_spec(scientific)

    verified = load_verified_inputs(scientific, unchecked_source(completion["certificate"]))
    scalar = completion["ocean_mean_trends_only"]

    if not isinstance(scalar, bool) or scalar != ocean_mean_exports(root):

        raise ValueError("Certified completion has a different export policy.")

    read_verified_result(product, verified, ocean_mean_trends_only=scalar)
    return product


def compute_attempt(
    root: Path,
    verified: VerifiedWorkerInputs,
    request: ExecutionRequest,
    attempt: Path,
    selected: dict[str, Json],
) -> Path:
    """
    Publishes a resident result receipt and completion without rereading fresh result arrays.
    """

    if request.batches is None:

        raise ValueError("Explicit batch widths are required.")

    event(attempt, "running")
    start, cpu = time.monotonic(), time.process_time()
    previous = signal.signal(signal.SIGTERM, terminated)

    try:

        scalar = selected["ocean_mean_trends_only"]
        assert isinstance(scalar, bool)
        result = jobs.execute_verified_pipeline(
            verified,
            BatchPolicy(*request.batches),
            intermediates=attempt / "intermediates" if selected["save_intermediates"] else None,
            ocean_mean_trends_only=scalar,
        )
        receipt = write_verified_result(result, attempt / "result", verified)
        completion = {
            "schema": COMPLETION,
            "task_id": verified.spec.task_id,
            "attempt_id": attempt.name,
            "result": receipt.path.relative_to(root).as_posix(),
            "scientific_identity": payload_digest(verified.spec),
            "certificate": selected["certificate"],
            "ocean_mean_trends_only": scalar,
            "spec": selected["spec"],
        }
        atomic_json(attempt / "completion.json", completion)
        atomic_json(root / "completions" / f"{verified.spec.task_id}.json", completion)
        event(attempt, "completed")
        return receipt.path

    except BaseException as error:

        event(
            attempt,
            "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
            str(error),
        )
        raise

    finally:

        signal.signal(signal.SIGTERM, previous)

        write_measurements(
            attempt,
            start,
            cpu,
            "certified calculation/publication; consumption excluded; peak RSS is process lifetime",
            enabled=request.measure_resources,
        )
