"""
Publishes reusable FFT-response inputs for independent local and SLURM load workers.
"""

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import xarray as xr

from symbolic_base_models import validate_output_directory
from symbolic_base_models.frozen_runtime import distribution_version, source_digest

from .contracts import InputProvenance, ModelSelection
from .inputs import verify_source
from .locking import kernel_lock
from .products import digest_file, publish_directory, read_payload, write_payload
from .response_io import load_response, selection_attributes
from .responses import PreparedResponse, prepare_response
from .spectral import FourierGeometry
from .study_records import digest

__all__ = ["ResponsePreparation", "read_prepared_response"]
SCHEMA = "load.prepared-response/v1"


def response_runtime() -> dict[str, str]:
    """
    Pins interpolation code and numerical versions without invalidating tables for load settings.
    """

    result = {name: distribution_version(name) for name in ("numpy", "xarray")}

    for name in ("responses.py", "love_numbers.py", "response_io.py"):

        path = Path(__file__).with_name(name)
        result[name] = source_digest(path) or digest_file(path)

    return result


def response_identity(
    selection: ModelSelection,
    count: int,
    step: float,
    limit: int,
    runtime: dict[str, str],
) -> str:
    """
    Binds native response bytes, exact FFT frequencies, degree coverage and implementation.
    """

    return digest(
        {
            "schema": SCHEMA,
            "selection": selection_attributes(selection),
            "sample_count": int(count),
            "time_step_seconds": float(step),
            "limit": int(limit),
            "runtime": runtime,
        }
    )


def response_dataset(
    response: PreparedResponse, geometry: FourierGeometry, identity: str
) -> xr.Dataset:
    """
    Wraps prepared arrays without copying their scientific buffers into an intermediate spectrum.
    """

    batch = response.batch(response.frequencies)
    return xr.Dataset(
        {"values": batch.values, "elastic": batch.elastic_values},
        attrs={
            "schema": SCHEMA,
            "identity": identity,
            "sample_count": geometry.sample_count,
            "time_step_seconds": geometry.time_step_seconds,
        },
    )


def decode_response(dataset: object, selection: ModelSelection) -> PreparedResponse:
    """
    Rejects malformed prepared inputs and verifies their model/grid/runtime identity.
    """

    if not isinstance(dataset, xr.Dataset) or dataset.attrs.get("schema") != SCHEMA:

        raise ValueError("Unsupported prepared-response schema.")

    count = dataset.attrs.get("sample_count")
    step = dataset.attrs.get("time_step_seconds")

    if not isinstance(count, int) or not isinstance(step, (int, float)):

        raise ValueError("Prepared response requires explicit FFT sample count and step.")

    if count < 3 or count % 2 != 1 or not np.isfinite(step) or step <= 0:

        raise ValueError("Prepared responses require an odd FFT count and positive finite step.")

    if any(
        (
            dataset["values"].dims != ("frequency", "degree", "boundary", "component"),
            dataset.elastic.dims != ("degree", "boundary", "component"),
            dataset["values"].attrs.get("units") != "1",
            dataset.elastic.attrs.get("units") != "1",
            dataset.frequency.attrs.get("units") != "Hz",
            not np.array_equal(dataset.boundary.values, ["load", "shear", "potential"]),
            not np.array_equal(dataset.component.values, ["h", "l", "k"]),
            dataset.attrs.get("identity")
            != response_identity(
                selection,
                count,
                float(step),
                dataset.sizes["degree"],
                response_runtime(),
            ),
            not np.array_equal(dataset.frequency.values, np.fft.rfftfreq(count, float(step))[1:]),
        )
    ):

        raise ValueError("Prepared response identity, conventions or FFT grid does not match.")

    return PreparedResponse(
        selection,
        dataset.frequency.values,
        dataset.degree.values,
        dataset["values"].values,
        dataset.elastic.values,
    )


def read_prepared_response(source: InputProvenance, selection: ModelSelection) -> PreparedResponse:
    """
    Verifies the pinned inventory and all array bytes before returning immutable shared inputs.
    """

    if source.role != "prepared_response" or source.path.name != "checksums.json":

        raise ValueError("Prepared response provenance must pin its checksum inventory.")

    verify_source(source)
    return decode_response(read_payload(source.path.parent), selection)


@dataclass
class ResponsePreparation:
    """
    Shares verified input identities across load assumptions while retaining no response payloads.
    """

    root: Path
    runtime: dict[str, str] = field(default_factory=response_runtime)
    sources: dict[str, InputProvenance] = field(default_factory=dict)

    def prepare(
        self,
        selection: ModelSelection,
        geometry: FourierGeometry,
        limit: int,
        frequency_width: int = 512,
    ) -> InputProvenance:
        """
        Publishes one immutable table per model/grid or verifies and reuses its existing bytes.
        """

        validate_output_directory(self.root, "load_models")
        identity = response_identity(
            selection,
            geometry.sample_count,
            geometry.time_step_seconds,
            limit,
            self.runtime,
        )

        if identity in self.sources:

            return self.sources[identity]

        destination = self.root.resolve() / identity

        with kernel_lock(self.root / "locks" / f"{identity}.lock", blocking=True):

            if not destination.exists():

                self.publish(destination, selection, geometry, limit, identity, frequency_width)

            source = InputProvenance(
                destination / "checksums.json",
                digest_file(destination / "checksums.json"),
                (destination / "checksums.json").stat().st_size,
                "prepared_response",
                "ALNA Love numbers interpolated once on the exact FFT grid.",
                (identity,),
            )
            response = read_prepared_response(source, selection)
            response.validate_grid(selection, geometry, limit)
            self.sources[identity] = source
            return source

    def publish(
        self,
        destination: Path,
        selection: ModelSelection,
        geometry: FourierGeometry,
        limit: int,
        identity: str,
        frequency_width: int,
    ) -> None:
        """
        Publishes a final prepared input from exclusive staging, preserving existing products.
        """

        source = load_response(selection, compact=True)
        response = prepare_response(source, selection, geometry, limit, frequency_width)
        temporary = Path(mkdtemp(prefix=".response-", suffix=".partial", dir=destination.parent))

        try:

            write_payload(response_dataset(response, geometry, identity), temporary)

            publish_directory(temporary, destination)

        finally:

            if temporary.exists():

                shutil.rmtree(temporary)
