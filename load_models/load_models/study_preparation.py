"""
Prepares pinned observations and full-history response coverage without reconstruction.
"""

import importlib
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import xarray as xr

from symbolic_base_models import validate_output_directory
from symbolic_base_models.frozen_runtime import distribution_version, source_digest

from .compact import geometry_from_axis
from .continental import uniform_continental_observations
from .contracts import (
    EwhReference,
    HarmonicConvention,
    InputProvenance,
    ModelSelection,
    SpatialPolicy,
    TimePolicy,
)
from .harmonics import analyse_grid, cell_areas, ewh_stokes_factor
from .history_time import SECONDS_PER_YEAR, build_time_axis, date_seconds
from .inputs import decode_binary_flags, verify_source
from .locking import kernel_lock
from .love_numbers import degree_neighbours
from .ocean import coastal_ocean
from .pole_preparation import IERS_POLE_MODEL
from .response_io import read_samples
from .spectral import FourierGeometry
from .study_recipe import EwhRecipe, Product, native_product_selector, resolve_refs
from .study_records import (
    FileRef,
    atomic_json,
    decode,
    digest,
    file_ref,
    mapping,
    owned_path,
    read_json,
    wire,
)
from .verification import file_digest

__all__ = [
    "CoverageSize",
    "CoverageGeometry",
    "CoverageInput",
    "CoverageRequest",
    "plan_coverage",
    "coverage_for_dates",
    "verify_coverage",
    "Grid",
    "Correction",
    "ProducerFrame",
    "ProducerConventions",
    "ProducerDeclaration",
    "verify_producer",
    "prepare_observations",
    "geographic_masks",
    "read_ewh_reference",
    "selected_reference",
    "write_dataset",
    "prepare_product",
    "ProductPreparation",
    "check_projection",
]


@dataclass(frozen=True)
class CoverageSize:
    """
    Specifies spatial cutoff and full temporal sampling.
    """

    harmonic_limit: int
    sample_count: int
    time_step_seconds: float


@dataclass(frozen=True)
class CoverageGeometry(CoverageSize):
    """
    Describes the complete odd Fourier history, including physical and bridge support.
    """

    origin: str
    first_seconds: float
    physical_forward_count: int
    bridge_intervals: int
    physical_bounds_seconds: tuple[float, float]


@dataclass(frozen=True)
class CoverageInput(CoverageGeometry):
    """
    Retains original epochs and the explicit history policy used for coverage.
    """

    observation_dates: tuple[str, ...]
    historical_dates: tuple[str, ...]
    source_support: tuple[FileRef, ...]
    time_policy: TimePolicy


@dataclass(frozen=True)
class CoverageRequest:
    """
    Requests all positive frequencies of the full history, without a DC response.
    """

    schema: Literal["load.study.coverage/v1"]
    input: CoverageInput
    degrees: tuple[int, ...]
    minimum_hz: float
    maximum_hz: float
    minimum_period_years: float
    maximum_period_years: float


def plan_coverage(inputs: CoverageInput) -> CoverageRequest:
    """
    Validates history geometry and computes inclusive per-degree bracketing bounds.
    """

    geometry = FourierGeometry(
        inputs.sample_count,
        inputs.time_step_seconds,
        inputs.first_seconds,
        inputs.origin,
        inputs.physical_forward_count,
        inputs.bridge_intervals,
        inputs.physical_bounds_seconds,
    )

    if inputs.harmonic_limit < 2 or not inputs.source_support or not inputs.historical_dates:

        raise ValueError("Coverage requires degrees one/two and actual historical source support.")

    dates = np.asarray(inputs.observation_dates, dtype="datetime64[s]")
    seconds = date_seconds(dates)
    historical = date_seconds(np.asarray(inputs.historical_dates, dtype="datetime64[s]"))

    if (
        not seconds.size
        or np.any(np.diff(seconds) <= 0)
        or np.any(np.diff(historical) <= 0)
        or historical[0] > 0
        or historical[-1] < date_seconds(np.array(["2018-01-01"], dtype="datetime64[s]"))[0]
    ):

        raise ValueError(
            "Coverage requires increasing full observation and 1900–2018 history epochs."
        )

    axis = build_time_axis(inputs.time_policy, xr.DataArray(dates, dims="observation"))
    actual = geometry_from_axis(axis)

    if actual != geometry:

        raise ValueError("Coverage geometry differs from the actual full history planning.")

    minimum = 1 / (inputs.sample_count * inputs.time_step_seconds)
    maximum = ((inputs.sample_count - 1) // 2) * minimum
    return CoverageRequest(
        "load.study.coverage/v1",
        inputs,
        tuple(range(1, inputs.harmonic_limit + 1)),
        minimum,
        maximum,
        1 / (maximum * SECONDS_PER_YEAR),
        1 / (minimum * SECONDS_PER_YEAR),
    )


def coverage_for_dates(
    dates: xr.DataArray, limit: int, policy: TimePolicy, sources: tuple[FileRef, ...]
) -> CoverageRequest:
    """
    Plans from every source epoch rather than the saved output interval.
    """

    geometry = geometry_from_axis(build_time_axis(policy, dates))
    return plan_coverage(
        CoverageInput(
            limit,
            geometry.sample_count,
            geometry.time_step_seconds,
            geometry.origin,
            geometry.first_seconds,
            geometry.physical_forward_count,
            geometry.bridge_intervals,
            geometry.physical_bounds_seconds,
            tuple(np.asarray(dates.values, dtype="datetime64[s]").astype(str)),
            tuple(f"{year}-01-01T00:00:00" for year in range(1900, 2019)),
            sources,
            policy,
        )
    )


def verify_coverage(selection: ModelSelection, request: CoverageRequest, task_id: str) -> None:
    """
    Requires sampled-degree brackets and frequency coverage before interpolation or execution.
    """

    for source in (selection.response, selection.elastic_reference):

        samples = read_samples(source, compact=True)

        sampled = np.unique(samples.degree.values).astype(np.float64)

        bracket_degrees = {
            neighbour
            for degree in request.degrees
            for neighbour in degree_neighbours(sampled, degree)[:2]
        }

        for sampled_degree in sorted(bracket_degrees):

            degree = int(sampled_degree)
            periods = samples.period_years.where(samples.degree == degree, drop=True).values

            if source.elastic:

                if periods.size != 1:

                    raise ValueError(
                        f"{task_id}: elastic control requires one sample at degree {degree}."
                    )

                continue

            available = (float(periods.min()), float(periods.max()))
            required = (request.minimum_period_years, request.maximum_period_years)

            if periods.size < 2 or available[0] > required[0] or available[1] < required[1]:

                raise ValueError(
                    f"{task_id}: degree {degree} requires periods {required}; "
                    f"available {available}."
                )


@dataclass(frozen=True)
class Grid:
    """
    Records the original geographic centre coordinates.
    """

    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]


@dataclass(frozen=True)
class Correction:
    """
    Pins explicit upstream correction evidence, including negative declarations.
    """

    name: str
    applied: bool
    evidence: FileRef


@dataclass(frozen=True)
class ProducerFrame:
    """
    Specifies original harmonic conventions.
    """

    schema: Literal["load.study.producer/v1"]
    units: Literal["mm"]
    reference_frame: str
    normalization: Literal["4pi"]
    condon_shortley_phase: Literal[False]
    longitude_direction: Literal["east"]


@dataclass(frozen=True)
class ProducerConventions(ProducerFrame):
    """
    Freezes original units, frame, cutoff, geographic grid and epoch flags.
    """

    harmonic_limit: int
    grid: Grid
    dates: tuple[str, ...]
    interpolation_variable: str
    mask_source: FileRef


@dataclass(frozen=True)
class ProducerDeclaration(ProducerConventions):
    """
    Retains upstream processing and the actual removed conventional pole model.
    """

    upstream_corrections: tuple[Correction, ...]
    conventional_pole_model: str
    correction_provenance: str
    ocean_pole_correction_provenance: str
    ddk: Literal[5, 7]

    def __post_init__(self) -> None:
        """
        Rejects absent/ambiguous producer interpretations.
        """

        names = [item.name for item in self.upstream_corrections]

        if len(set(names)) != len(names) or not {"TN-14", "GIA"} <= set(names):

            raise ValueError("Producer must explicitly declare TN-14 and GIA corrections.")

        if self.conventional_pole_model != IERS_POLE_MODEL:

            raise ValueError(
                "Prepare explicit pole arrays or select the supported IERS pole model."
            )

        for value in (
            self.reference_frame,
            self.interpolation_variable,
            self.correction_provenance,
            self.ocean_pole_correction_provenance,
        ):

            if value.strip().lower() in ("", "unknown", "unspecified", "none"):

                raise ValueError("Producer frame and correction provenance must be explicit.")


def verify_producer(product: Product, dataset: xr.Dataset, parent: Path) -> ProducerDeclaration:
    """
    Checks source declarations against pinned producer evidence and original data attributes.
    """

    source = product.declarations.source(parent)
    declaration = decode(
        ProducerDeclaration,
        resolve_refs(read_json(source.path), source.path.parent),
        str(source.path),
    )
    producer_path = product.producer_record.source(parent).path
    record = mapping(read_json(producer_path))
    expected = wire(declaration)
    selector = native_product_selector(product.selector)
    evidence = record.get(selector, record)

    if product.selector == "uniform_ddk5" and selector not in record:

        raise ValueError("Uniform DDK5 requires explicitly pinned CSR DDK5 producer evidence.")

    if not isinstance(evidence, dict):

        raise ValueError("Producer record must contain an explicit product declaration.")

    # A producer-owned declaration may be embedded in its broader processing record.
    evidence = mapping(resolve_refs(evidence.get("declaration", evidence), producer_path.parent))

    for key, value in expected.items():

        if key != "schema" and evidence.get(key) != value:

            raise ValueError(f"Producer record conflicts with declaration field {key}.")

    source_checks = (
        dataset.ewh.dims == ("time", "lat", "lon"),
        dataset.ewh.attrs.get("units") == declaration.units,
        np.array_equal(dataset.lat, declaration.grid.latitudes),
        np.array_equal(dataset.lon, declaration.grid.longitudes),
        tuple(np.asarray(dataset.time.values, dtype="datetime64[s]").astype(str))
        == declaration.dates,
        declaration.reference_frame == product.ewh_reference.reference_frame,
        declaration.ddk == (7 if product.selector == "filled_mssa" else 5),
    )

    if not all(source_checks):

        raise ValueError(
            "Producer declarations conflict with actual source grid/dates/units/reference."
        )

    for key in (
        "reference_frame",
        "normalization",
        "condon_shortley_phase",
        "longitude_direction",
        "harmonic_limit",
        "conventional_pole_model",
        "correction_provenance",
        "ocean_pole_correction_provenance",
        "ddk",
    ):

        if key in dataset.attrs and dataset.attrs[key] != expected[key]:

            raise ValueError(f"Source attribute conflicts with producer field {key}.")

    declaration.mask_source.source(parent)

    for correction in declaration.upstream_corrections:

        correction.evidence.source(parent)

    return declaration


def prepare_observations(dataset: xr.Dataset, policy: SpatialPolicy, flag: str) -> xr.Dataset:
    """
    Coarsens EWH only for a declared 20-degree check while retaining every original epoch/flag.
    """

    if dataset.ewh.dims != ("time", "lat", "lon") or dataset.ewh.attrs.get("units") != "mm":

        raise ValueError("Observation preparation requires time/lat/lon EWH in mm.")

    latitude = np.asarray(policy.quadrature_latitudes)
    longitude = np.asarray(policy.quadrature_longitudes)
    native = np.array_equal(dataset.lat, latitude) and np.array_equal(dataset.lon, longitude)

    if not native and not (
        policy.harmonic_limit == 8
        and np.array_equal(latitude, np.arange(80, -90, -20))
        and np.array_equal(longitude, np.arange(-170, 180, 20))
        and dataset.sizes["lat"] >= len(latitude)
        and dataset.sizes["lon"] >= len(longitude)
    ):

        raise ValueError("Only explicit 20-degree/L=8 workflow checks may coarsen observations.")

    flags = decode_binary_flags(dataset[flag])

    if flags.dims != ("time",):

        raise ValueError("Original interpolation flags must have only the time dimension.")

    date_seconds(dataset.time.values)

    if np.any(np.diff(dataset.time.values) <= np.timedelta64(0, "s")):

        raise ValueError("Original epochs must be unique and increasing.")

    selected_field = dataset.ewh if native else dataset.ewh.interp(lat=latitude, lon=longitude)

    if not np.isfinite(selected_field.values).all():

        raise ValueError("Prepared EWH contains missing or invalid values.")

    return xr.Dataset(
        {"ewh": selected_field, "interpolated": flags.astype(np.int8)},
        attrs={
            **dataset.attrs,
            "resampling": "none" if native else "bilinear 20-degree pipeline check",
            "source_dates_retained": "all; including monthly join and outer support",
        },
    )


def geographic_masks(source: InputProvenance, policy: SpatialPolicy, radius: float) -> xr.Dataset:
    """
    Evaluates pinned EPSG:4326 land polygons at grid centres; boundary points remain land.
    """

    verify_source(source)
    geopandas = importlib.import_module("geopandas")
    shapely = importlib.import_module("shapely")
    continents = geopandas.read_file(source.path)

    if continents.crs is None or continents.crs.to_epsg() != 4326:

        raise ValueError("Geographic mask geometry must declare EPSG:4326.")

    lat = xr.DataArray(list(policy.quadrature_latitudes), dims="lat")
    lon = xr.DataArray(list(policy.quadrature_longitudes), dims="lon")
    longitude, latitude = np.meshgrid(lon.values, lat.values)
    ocean = ~shapely.intersects_xy(continents.geometry.union_all(), longitude, latitude)
    result = xr.Dataset(
        {
            "ocean": (("lat", "lon"), ocean.astype(np.int8)),
            "cell_area_m2": cell_areas(lat, lon, radius),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "geographic_geometry_sha256": source.sha256,
            "geographic_mask_rule": "unbuffered polygon intersections; boundaries are land",
        },
    )
    result["ocean_buffered"] = coastal_ocean(result.ocean.astype(bool), radius, 300, source)
    result["ocean_buffered"] = result.ocean_buffered.astype(np.int8)
    return result


def read_ewh_reference(recipe: EwhRecipe, parent: Path) -> EwhReference:
    """
    Loads the original dimensionless per-degree conversion table without substituting ALNA.
    """

    source = recipe.source.source(parent)

    with xr.open_dataset(source.path) as dataset:

        values = dataset[recipe.variable].load()

    if (
        values.dims != ("degree",)
        or values.attrs.get("units") != "1"
        or not np.isfinite(values).all()
    ):

        raise ValueError("EWH conversion reference requires finite dimensionless degree values.")

    result = EwhReference(
        values,
        recipe.earth_radius_m,
        recipe.earth_density_kg_m3,
        recipe.water_density_kg_m3,
        source,
        recipe.reference_frame,
    )
    ewh_stokes_factor(result, values.degree)
    return result


def selected_reference(original: EwhReference, selection: ModelSelection) -> EwhReference:
    """
    Derives selected load k from the explicitly compatible elastic control, preserving constants.
    """

    samples = read_samples(selection.elastic_reference, compact=True)
    values = samples.sel(boundary="load", component="k").real
    degree = np.arange(1, int(values.degree.max()) + 1)
    potential = xr.DataArray(
        np.interp(degree, values.degree.values, values.values),
        dims="degree",
        coords={"degree": degree},
        attrs={"units": "1"},
    )
    result = replace(
        original,
        load_potential=potential,
        provenance=selection.elastic_reference.model,
        reference_frame=selection.reference_frame,
    )
    ewh_stokes_factor(result, potential.degree)
    return result


def write_dataset(dataset: xr.Dataset, path: Path) -> None:
    """
    Writes final prepared inputs exclusively; existing files are verified by their metadata owner.
    """

    if path.exists():

        with xr.open_dataset(path) as existing:

            xr.testing.assert_identical(existing.load(), dataset)

        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4()}.nc")

    try:

        dataset.to_netcdf(temporary, mode="w")

        with temporary.open("rb") as stream:

            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:

        temporary.unlink(missing_ok=True)


def adapt_observations(
    product: Product, policy: SpatialPolicy, parent: Path
) -> tuple[xr.Dataset, ProducerDeclaration]:
    """
    Loads selected source variables and applies the established producer conversion.
    """

    declaration_source = product.declarations.source(parent)
    declaration = decode(
        ProducerDeclaration,
        resolve_refs(read_json(declaration_source.path), declaration_source.path.parent),
    )

    with xr.open_dataset(product.source.source(parent).path) as original_source:

        original = original_source[["ewh", declaration.interpolation_variable]].load()

    declaration = verify_producer(product, original, parent)

    if policy.harmonic_limit > declaration.harmonic_limit:

        raise ValueError("Requested cutoff exceeds the actual producer cutoff.")

    prepared = prepare_observations(original, policy, declaration.interpolation_variable)
    prepared.attrs.update(
        {
            "contemporary_product": "filled_mssa" if product.selector == "filled_mssa" else "ddk5",
            "conventional_pole_model": declaration.conventional_pole_model,
            "correction_provenance": declaration.correction_provenance,
            "ocean_pole_correction_provenance": declaration.ocean_pole_correction_provenance,
        }
    )
    return prepared, declaration


def prepare_product(
    product: Product,
    policy: SpatialPolicy,
    root: Path,
    parent: Path,
    uniform_continents: bool = False,
) -> tuple[FileRef, FileRef, ProducerDeclaration]:
    """
    Publishes owned observations/masks and records source, geometry and transformation identities.
    """

    binding, experiment = product_binding(product, policy, uniform_continents)
    destination = owned_path(root, f"prepared_inputs/{binding}")
    previous = prepared_product(destination, product, policy, parent, root, experiment)

    if previous is not None:

        return previous

    prepared, declaration = adapt_observations(product, policy, parent)
    masks = geographic_masks(
        declaration.mask_source.source(parent), policy, product.ewh_reference.earth_radius_m
    )

    uniform_continents = uniform_continents or product.selector == "uniform_ddk5"

    if uniform_continents:

        prepared = uniform_continental_observations(prepared, masks)

    if product.selector == "uniform_ddk5":

        prepared.attrs["grace_solution"] = product.selector
        prepared.attrs["artificial_source_solution"] = "csr_ddk5"
        prepared.attrs["ddk"] = 5

    projection = check_projection(prepared, masks, policy, declaration.reference_frame)

    observations = destination / "observations.nc"
    write_dataset(prepared, observations)
    write_dataset(masks, destination / "masks.nc")
    references = (
        file_ref(observations, root, "contemporary"),
        file_ref(destination / "masks.nc", root, "spatial_masks"),
    )
    atomic_json(
        destination / "preparation.json",
        {
            "product": wire(product),
            **experiment,
            "declaration": wire(declaration),
            "spatial": wire(policy),
            "outputs": [wire(item) for item in references],
            "projection_rank": projection.attrs["projection_rank"],
            "projection_condition": projection.attrs["projection_condition"],
            "geographic_mask_sha256": digest(masks.ocean.values.tolist()),
            "cell_area_sha256": digest(masks.cell_area_m2.values.tolist()),
        },
    )
    return *references, declaration


def product_binding(
    product: Product, policy: SpatialPolicy, uniform_continents: bool
) -> tuple[str, dict[str, str]]:
    """
    Pins conversion code and spatial-library versions as well as input/grid policy.
    """

    experiment = (
        {"spatial_hypothesis": "uniform_continents/v1"}
        if uniform_continents or product.selector == "uniform_ddk5"
        else {}
    )
    implementation = {
        name: source_digest(Path(__file__).with_name(name))
        or file_digest(Path(__file__).with_name(name))
        for name in ("study_preparation.py", "ocean.py", "continental.py", "harmonics.py")
    }
    versions = {
        name: distribution_version(name)
        for name in ("numpy", "xarray", "scipy", "geopandas", "pyproj", "shapely")
    }
    return (
        digest(
            {
                "schema": "load.prepared-inputs/v2",
                "product": wire(product),
                "spatial": wire(policy),
                "implementation": implementation,
                "versions": versions,
                **experiment,
            }
        ),
        experiment,
    )


def prepared_product(
    destination: Path,
    product: Product,
    policy: SpatialPolicy,
    parent: Path,
    root: Path,
    experiment: dict[str, str],
) -> tuple[FileRef, FileRef, ProducerDeclaration] | None:
    """
    Verifies a completed adaptation before opening or reconstructing original arrays.
    """

    receipt = destination / "preparation.json"

    if not receipt.exists():

        return None

    record = mapping(read_json(receipt))

    if (
        record.get("product") != wire(product)
        or record.get("spatial") != wire(policy)
        or any(record.get(name) != value for name, value in experiment.items())
    ):

        raise ValueError("Prepared product receipt differs from its input/geometry binding.")

    for reference in (product.source, product.producer_record, product.declarations):

        reference.source(parent)

    declaration_source = product.declarations.source(parent)
    declaration = decode(
        ProducerDeclaration,
        resolve_refs(read_json(declaration_source.path), declaration_source.path.parent),
    )

    if record.get("declaration") != wire(declaration):

        raise ValueError("Prepared declaration differs from its pinned source.")

    declaration.mask_source.source(parent)

    for correction in declaration.upstream_corrections:

        correction.evidence.source(parent)

    outputs = record.get("outputs")

    if not isinstance(outputs, list) or len(outputs) != 2:

        raise ValueError("Prepared product requires observation and mask references.")

    references = tuple(decode(FileRef, value) for value in outputs)

    for reference, name in zip(references, ("observations.nc", "masks.nc"), strict=True):

        if reference.source(root, owned=True).path != (destination / name).resolve():

            raise ValueError("Prepared output path differs from its owning product.")

    return references[0], references[1], declaration


@dataclass
class ProductPreparation:
    """
    Shares immutable producer-owned adaptations without retaining their scientific arrays.
    """

    root: Path
    prepared: dict[str, tuple[FileRef, FileRef, ProducerDeclaration]] = field(default_factory=dict)

    def prepare(
        self,
        product: Product,
        policy: SpatialPolicy,
        parent: Path,
        uniform_continents: bool = False,
    ) -> tuple[FileRef, FileRef, ProducerDeclaration]:
        """
        Reuses one compatible adaptation across history studies in a preparation session.
        """

        validate_output_directory(self.root, "load_models")
        binding, unused_experiment = product_binding(product, policy, uniform_continents)

        with kernel_lock(self.root / "locks" / f"{binding}.lock", blocking=True):

            references = prepare_product(product, policy, self.root, parent, uniform_continents)
            self.prepared[binding] = (
                replace(references[0], path=str(self.root / references[0].path)),
                replace(references[1], path=str(self.root / references[1].path)),
                references[2],
            )

        return self.prepared[binding]


def check_projection(
    prepared: xr.Dataset, masks: xr.Dataset, policy: SpatialPolicy, frame: str
) -> xr.DataArray:
    """
    Establishes rank and conditioning with one epoch before numerical histories are allocated.
    """

    projection = analyse_grid(
        prepared.ewh.isel(time=slice(0, 1)),
        masks.cell_area_m2,
        policy.harmonic_limit,
        HarmonicConvention(frame),
    )

    if (
        projection.attrs["projection_rank"] != (policy.harmonic_limit + 1) ** 2
        or projection.attrs["projection_condition"] * float(np.spacing(np.float32(1)))
        > policy.conditioning_relative_error_budget
    ):

        raise ValueError("Prepared projection fails the declared rank/conditioning budget.")

    return projection
