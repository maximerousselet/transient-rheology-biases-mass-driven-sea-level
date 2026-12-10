"""
Prepares and consumes explicit v2 numerical dependencies independently of provenance-only originals.
"""

import csv
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TypedDict

import xarray as xr

from symbolic_base_models import validate_output_directory
from symbolic_base_models.frozen_runtime import distribution_version

from .compact import geometry_from_axis
from .consumption import read_verified_bytes, read_verified_dataset
from .contracts import CompactRunSpec, InputProvenance, RunSpec
from .history_time import build_time_axis
from .history_uncertainty import ensemble_history_bounds
from .inputs import (
    conservative_history_rows,
    decode_binary_flags,
    pole_from_text,
    selected_history,
    validate_prepared_inputs,
)
from .leakage import checked_ddk_matrix, load_ddk_kernel
from .locking import kernel_lock
from .ocean import quadrature_inputs
from .products import payload_digest, runtime_identity, verify_spec
from .response_io import unique_json_object
from .response_products import ResponsePreparation, read_prepared_response
from .responses import PreparedResponse
from .study_preparation import write_dataset
from .study_records import (
    FileRef,
    Json,
    atomic_json,
    decode,
    exact,
    file_ref,
    mapping,
    read_json,
    wire,
)

__all__ = [
    "PublicationBinding",
    "VerifiedWorkerInputs",
    "prepare_worker_inputs",
    "load_verified_inputs",
]
SCHEMA = "load.worker-inputs/v2"
PREPARATION_DISTRIBUTIONS = ("geopandas", "pyproj", "shapely", "pandas")


class PublicationBinding(TypedDict):
    """
    Pins consumed inputs and execution independently of request controls and export policy.
    """

    spec_sha256: str
    runtime: dict[str, str]
    certificate_sha256: str


@dataclass(frozen=True)
class VerifiedWorkerInputs:
    """
    Carries resident numerical arrays and their authenticated preparation/runtime association.
    """

    spec: RunSpec
    inputs: xr.Dataset
    response: PreparedResponse
    kernel: xr.Dataset
    certificate_sha256: str
    runtime: dict[str, str]

    def publication_binding(self) -> PublicationBinding:
        """
        Binds fresh publication to the unchanged public scientific specification.
        """

        return {
            "spec_sha256": payload_digest(CompactRunSpec(self.spec)),
            "runtime": self.runtime,
            "certificate_sha256": self.certificate_sha256,
        }


def provenance_record(source: InputProvenance) -> dict[str, Json]:
    """
    Serializes absolute provenance without changing its original interpretation.
    """

    return wire(
        FileRef(
            path=str(source.path),
            sha256=source.sha256,
            size_bytes=source.size_bytes,
            role=source.role,
            citation=source.citation,
            transformations=source.transformations,
        )
    )


def certificate_source(path: Path) -> InputProvenance:
    """
    Pins a published certificate for inclusion in an authenticated execution descriptor.
    """

    content = path.read_bytes()
    return InputProvenance(
        path.resolve(),
        hashlib.sha256(content).hexdigest(),
        len(content),
        "worker_certificate",
        "Verified load preparation and numerical dependency certificate.",
        (SCHEMA,),
    )


def numerical_sources(spec: RunSpec) -> dict[str, InputProvenance]:
    """
    Identifies mandatory consumed roles without opening provenance-only source paths.
    """

    sources = {source.role: source for source in spec.inputs.sources}

    if len(sources) != len(spec.inputs.sources):

        raise ValueError("Input source roles must be unique.")

    if spec.settings.history.history_method not in (
        "conservative",
        "percentile",
        "sigma",
        "minmax",
    ):

        raise ValueError("Certified execution requires a supported explicit history method.")

    if spec.settings.history.history_case not in ("mean", "lower", "upper") or any(
        value.strip().lower() in ("", "unknown", "unspecified", "none")
        for value in (
            spec.inputs.pole_correction_provenance,
            spec.inputs.ocean_pole_correction_provenance,
        )
    ):

        raise ValueError(
            "Certified execution requires an explicit history case and pole provenance."
        )

    if "frederikse_csv" not in sources:

        raise ValueError("Certified history requires its original CSV provenance.")

    history = (
        "frederikse_csv"
        if spec.settings.history.history_method == "conservative"
        else "frederikse_ensemble"
    )
    required = (history, "pole_c01", "contemporary", "spatial_masks", "ddk_kernel")

    if any(role not in sources for role in required):

        raise ValueError("Missing a required numerical input role.")

    return {role: sources[role] for role in required}


def prepare_worker_inputs(
    spec: RunSpec, root: Path, *, shared_root: Path | None = None
) -> InputProvenance:
    """
    Certifies originals and publishes selected DDK/coastal inputs without changing RunSpec.
    """

    validate_output_directory(root, "load_models")
    shared_root = root if shared_root is None else shared_root
    validate_output_directory(shared_root, "load_models")
    verify_spec(spec)
    runtime = runtime_identity()
    preparation_runtime = {name: distribution_version(name) for name in PREPARATION_DISTRIBUTIONS}
    binding = payload_digest((SCHEMA, spec, runtime, preparation_runtime))
    destination = root.resolve() / "worker_inputs" / binding

    with kernel_lock(root / "locks" / f"{binding}.lock", blocking=True):

        certificate = destination / "certificate.json"

        if certificate.exists():

            source = certificate_source(certificate)
            record = read_certificate(spec, source)

            for value in mapping(record["numerical_sources"]).values():

                reference = decode(FileRef, value)
                reference.source(Path.cwd())

            return source

        selected = prepare_dependencies(spec, shared_root)
        atomic_json(
            certificate,
            {
                "schema": SCHEMA,
                "spec_sha256": payload_digest(spec),
                "runtime": runtime,
                "preparation_runtime": preparation_runtime,
                "numerical_sources": {
                    role: provenance_record(source) for role, source in selected.items()
                },
                "preparation_evidence": [
                    provenance_record(source) for source in spec.inputs.sources
                ],
                "coastal_buffer_km": 300,
            },
        )
        return certificate_source(certificate)


def shared_dataset(
    root: Path, role: str, binding: str, produce: Callable[[], xr.Dataset]
) -> InputProvenance:
    """
    Publishes one immutable producer-owned numerical dependency and verifies existing receipts.
    """

    destination = root.resolve() / role / binding
    receipt = destination / "preparation.json"

    with kernel_lock(root / "locks" / f"{role}-{binding}.lock", blocking=True):

        if receipt.exists():

            record = exact(
                read_json(receipt), "schema binding output", "load.prepared-numerical/v1"
            )

            if record["binding"] != binding:

                raise ValueError("Prepared numerical receipt has a different conversion binding.")

            reference = decode(FileRef, record["output"])
            source = reference.source(destination, owned=True)

            if source.role != role or source.path != (destination / "input.nc").resolve():

                raise ValueError("Prepared numerical output differs from its owning product.")

            return source

        path = destination / "input.nc"
        write_dataset(produce(), path)
        reference = file_ref(path, destination, role)
        atomic_json(
            receipt,
            {"schema": "load.prepared-numerical/v1", "binding": binding, "output": wire(reference)},
        )
        return reference.source(destination, owned=True)


def prepared_masks(spec: RunSpec, source: InputProvenance, root: Path) -> InputProvenance:
    """
    Reuses buffered producer masks, preparing a shared legacy conversion only when absent.
    """

    with xr.open_dataset(source.path) as masks:

        if "ocean_buffered" in masks:

            return source

    geometry = next((item for item in spec.inputs.sources if item.role == "spatial_geometry"), None)
    binding = payload_digest(
        (
            "load.buffered-mask/v1",
            source,
            geometry,
            spec.settings.spatial,
            spec.inputs.selected_ewh_reference.earth_radius_m,
            runtime_identity(),
            {name: distribution_version(name) for name in PREPARATION_DISTRIBUTIONS},
        )
    )

    def produce() -> xr.Dataset:
        """
        Applies the established 300 km policy only for a missing shared mask.
        """

        with xr.open_dataset(source.path) as dataset:

            loaded = dataset[["ocean", "cell_area_m2"]].load()

        loaded["ocean"] = decode_binary_flags(loaded.ocean)
        grid = quadrature_inputs(loaded, spec)

        if loaded.ocean.dims == ("quad_lat", "quad_lon"):

            grid = grid.rename(lat="quad_lat", lon="quad_lon")

        return grid

    return shared_dataset(root, "spatial_masks", binding, produce)


def prepared_ddk(spec: RunSpec, source: InputProvenance, level: int, root: Path) -> InputProvenance:
    """
    Shares one selected-degree DDK matrix across rheologies and historical cases.
    """

    limit = spec.settings.spatial.harmonic_limit
    binding = payload_digest(("load.selected-ddk/v1", source, level, limit, runtime_identity()))

    def produce() -> xr.Dataset:
        """
        Uses the public toolbox reader only when its immutable selected input is missing.
        """

        return load_ddk_kernel(source, level, limit)

    return shared_dataset(root, "prepared_ddk", binding, produce)


def prepare_dependencies(spec: RunSpec, root: Path) -> dict[str, InputProvenance]:
    """
    Selects shared masks/DDK/responses using metadata without reconstructing histories or EWH.
    """

    selected = numerical_sources(spec)
    selected["spatial_masks"] = prepared_masks(spec, selected["spatial_masks"], root)

    with xr.open_dataset(selected["contemporary"].path) as contemporary:

        level = 7 if contemporary.attrs.get("contemporary_product") == "filled_mssa" else 5

    selected["prepared_ddk"] = prepared_ddk(spec, selected.pop("ddk_kernel"), level, root)
    prepared = next(
        (source for source in spec.inputs.sources if source.role == "prepared_response"), None
    )

    if prepared is None:

        with xr.open_dataset(selected["contemporary"].path) as contemporary:

            dates = contemporary.time.load()

        geometry = geometry_from_axis(build_time_axis(spec.settings.time, dates))
        prepared = ResponsePreparation(root / "prepared_responses").prepare(
            spec.inputs.response, geometry, spec.settings.spatial.harmonic_limit
        )

    read_prepared_response(prepared, spec.inputs.response)
    selected["prepared_response"] = prepared
    return selected


def read_certificate(spec: RunSpec, source: InputProvenance) -> dict[str, Json]:
    """
    Authenticates the v2 certificate and rejects stale source/spec/runtime associations.
    """

    if source.role != "worker_certificate":

        raise ValueError("Expected an explicit worker_certificate input.")

    record = exact(
        json.loads(read_verified_bytes(source), object_pairs_hook=unique_json_object),
        "schema spec_sha256 runtime preparation_runtime numerical_sources "
        "preparation_evidence coastal_buffer_km",
        SCHEMA,
    )

    preparation = exact(record["preparation_runtime"], " ".join(PREPARATION_DISTRIBUTIONS))

    if any(not isinstance(value, str) or not value for value in preparation.values()):

        raise ValueError("Worker certificate must pin preparation distribution versions.")

    if record["spec_sha256"] != payload_digest(spec) or record["runtime"] != runtime_identity():

        raise ValueError("Worker certificate belongs to a different specification or runtime.")

    if record["coastal_buffer_km"] != 300 or record["preparation_evidence"] != [
        provenance_record(item) for item in spec.inputs.sources
    ]:

        raise ValueError("Worker certificate preparation evidence differs from its specification.")

    return record


def certificate_dependencies(record: dict[str, Json]) -> dict[str, InputProvenance]:
    """
    Decodes only consumed dependencies while leaving original evidence unopened.
    """

    result: dict[str, InputProvenance] = {}

    for role, value in mapping(record["numerical_sources"]).items():

        reference = decode(FileRef, value)

        if reference.role != role or not Path(reference.path).is_absolute():

            raise ValueError("Certificate numerical role/path association differs.")

        result[role] = reference.unverified_source()

    return result


def consumed_history(spec: RunSpec, sources: dict[str, InputProvenance]) -> xr.Dataset:
    """
    Derives one history from its consumed CSV or selected ensemble variable in memory.
    """

    policy = spec.settings.history

    if policy.history_method is None:

        raise ValueError("Certified execution requires an explicit history method.")

    original = next(source for source in spec.inputs.sources if source.role == "frederikse_csv")

    if policy.history_method == "conservative":

        rows = list(
            csv.DictReader(StringIO(read_verified_bytes(sources["frederikse_csv"]).decode()))
        )
        bounds = conservative_history_rows(rows)

    else:

        ensemble = sources["frederikse_ensemble"]
        bounds = ensemble_history_bounds(
            read_verified_dataset(ensemble, ("Barystatic",)), policy.history_method
        )
        bounds.attrs["history_ensemble_sha256"] = ensemble.sha256

    return selected_history(bounds, original, policy)


def consumed_fields(sources: dict[str, InputProvenance]) -> xr.Dataset:
    """
    Consumes only prepared observations/masks and enforces Boolean flag boundaries.
    """

    observation = read_verified_dataset(sources["contemporary"], ("ewh", "interpolated"))
    observation = observation.rename(time="observation", ewh="contemporary_ewh")
    observation["interpolated"] = decode_binary_flags(observation.interpolated)
    masks = read_verified_dataset(
        sources["spatial_masks"], ("ocean", "cell_area_m2", "ocean_buffered")
    )

    for name in ("ocean", "ocean_buffered"):

        masks[name] = decode_binary_flags(masks[name])

    return xr.merge(
        (observation, masks), join="exact", compat="identical", combine_attrs="drop_conflicts"
    )


def load_verified_inputs(spec: RunSpec, certificate: InputProvenance) -> VerifiedWorkerInputs:
    """
    Consumes certified numerical bytes once; provenance-only original paths may be unavailable.
    """

    record = read_certificate(spec, certificate)
    sources = certificate_dependencies(record)
    history_role = (
        "frederikse_csv"
        if spec.settings.history.history_method == "conservative"
        else "frederikse_ensemble"
    )
    expected = {
        history_role,
        "pole_c01",
        "contemporary",
        "spatial_masks",
        "prepared_ddk",
        "prepared_response",
    }

    if set(sources) != expected:

        raise ValueError("Certificate has missing or unrelated numerical dependencies.")

    original = numerical_sources(spec)

    for role in (history_role, "pole_c01", "contemporary"):

        if sources[role] != original[role]:

            raise ValueError(
                "Certificate substituted a numerical source from another specification."
            )

    inputs = xr.merge(
        (
            consumed_fields(sources),
            consumed_history(spec, sources),
            pole_from_text(read_verified_bytes(sources["pole_c01"]).decode(), sources["pole_c01"]),
        ),
        join="exact",
        compat="identical",
        combine_attrs="drop_conflicts",
    )
    validate_prepared_inputs(inputs)
    quadrature_inputs(inputs, spec)
    kernel = read_verified_dataset(sources["prepared_ddk"])
    checked_ddk_matrix(kernel, spec.settings.spatial.harmonic_limit)
    response = read_prepared_response(sources["prepared_response"], spec.inputs.response)
    geometry = geometry_from_axis(build_time_axis(spec.settings.time, inputs.observation))
    response.validate_grid(spec.inputs.response, geometry, spec.settings.spatial.harmonic_limit)

    for dataset in (inputs, kernel):

        for variable in dataset.variables.values():

            variable.values.flags.writeable = False

    return VerifiedWorkerInputs(
        spec, inputs, response, kernel, certificate.sha256, runtime_identity()
    )
