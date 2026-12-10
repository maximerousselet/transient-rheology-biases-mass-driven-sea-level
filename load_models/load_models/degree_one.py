"""
Solves serial four-unknown ocean constraints in ALNA's isomorphic frame.
"""

import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .compact import validate_response_batch, validate_spectral_batch
from .contracts import (
    BatchPolicy,
    LoveNumberResponse,
    ResponseBatch,
    RunSpec,
    SpectralBatch,
    StageDiagnostics,
    StageResult,
    validate_harmonics,
)
from .harmonics import check_convention, harmonic_basis, synthesise_packed
from .packing import batch_slices, mode_indices, pack_block, unpack_block
from .regular_harmonics import synthesis
from .response_io import REFERENCE_FRAME
from .spectral import (
    FourierGeometry,
    OwnedSpectrum,
    SamplingPlan,
    inverse_block,
    sample_block,
)

__all__ = [
    "invert_degree_one",
    "solve_ocean_system",
    "PackedOceanResult",
    "invert_packed_degree_one",
    "checked_ocean_response",
    "sampled_ocean_fields",
    "ocean_response_spectrum",
    "solve_packed_ocean",
    "validate_packed_ocean_spec",
    "solve_packed_frequency",
    "sampled_ocean_residual",
]


def solve_ocean_system(
    matrix: np.ndarray,
    target: np.ndarray,
    areas: NDArray[np.float64],
    error_budget: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solves square-root-area weighted complex equations, rejecting rank and precision failures.
    """

    if any(
        (
            matrix.ndim != 2,
            matrix.shape != (target.size, 4),
            target.ndim != 1,
            areas.shape != target.shape,
            not np.isfinite(matrix).all(),
            not np.isfinite(target).all(),
            not np.isfinite(areas).all(),
            np.any(areas <= 0),
            not np.isfinite(error_budget),
            error_budget <= 0,
        )
    ):

        raise ValueError("Ocean solve requires finite four-column equations, areas and budget.")

    weights = np.sqrt(areas / areas.sum()).astype(np.real(matrix).dtype)
    epsilon = float(np.spacing(np.real(matrix).dtype.type(1)))
    solution, _, rank, singular = np.linalg.lstsq(
        weights[:, None] * matrix,
        weights * target,
        rcond=epsilon * max(matrix.shape),
    )

    if rank != 4:

        raise np.linalg.LinAlgError("Degree-one ocean system has rank below four.")

    if singular[0] / singular[-1] * epsilon > error_budget:

        raise np.linalg.LinAlgError("Degree-one conditioning exceeds the declared error budget.")

    return solution, matrix @ solution - target, singular


@dataclass(frozen=True)
class OceanGeometry:
    """
    Retains only selected quadrature rows and harmonic column identities.
    """

    basis: NDArray[np.float64]
    latitudes: np.ndarray
    longitudes: np.ndarray
    areas: NDArray[np.float64]
    points: NDArray[np.int64]


def ocean_geometry(selection: xr.Dataset, spec: RunSpec) -> OceanGeometry:
    """
    Validates a fixed selected-ocean mask on the declared independent quadrature.
    """

    mask = selection.degree_one_selection
    areas = selection.cell_area_m2
    ocean = selection.ocean
    xr.align(mask, areas, ocean, join="exact")

    if any(
        (
            mask.dims != ("lat", "lon"),
            areas.dims != mask.dims,
            ocean.dims != mask.dims,
            mask.dtype != bool,
            ocean.dtype != bool,
            bool((mask & ~ocean).any()),
            areas.attrs.get("units") != "m2",
            not np.isfinite(areas.values).all(),
            np.any(areas.values <= 0),
            not np.array_equal(mask.lat.values, spec.settings.spatial.quadrature_latitudes),
            not np.array_equal(mask.lon.values, spec.settings.spatial.quadrature_longitudes),
            mask.attrs.get("threshold_mm_per_year") != spec.settings.spatial.threshold_mm_per_year,
        )
    ):

        raise ValueError("Degree-one selection must declare the trial threshold and quadrature.")

    points = np.flatnonzero(mask.values.ravel())

    if points.size < 4:

        raise ValueError("Degree-one selection needs at least four ocean points.")

    basis, unused_indices = harmonic_basis(mask.lat, mask.lon, 1)

    return OceanGeometry(
        basis[points],
        mask.lat.values,
        mask.lon.values,
        areas.values.ravel()[points],
        points,
    )


def validate_stage(stage: StageResult, response: LoveNumberResponse, spec: RunSpec) -> None:
    """
    Requires a complete odd FFT and matching declared isomorphic-frame responses.
    """

    validate_harmonics(stage.coefficients, "frequency")
    check_convention(stage.convention)
    frequencies = stage.coefficients.frequency.values
    count = frequencies.size

    if any(
        (
            stage.stage != "reestimation",
            stage.convention != spec.convention,
            stage.convention.reference_frame != REFERENCE_FRAME,
            stage.ewh_reference.reference_frame != REFERENCE_FRAME,
            response.selection != spec.inputs.response,
            response.selection.reference_frame != REFERENCE_FRAME,
            response.fourier_sign != "exp(+i omega t)",
            stage.coefficients.sizes["degree"] != spec.settings.spatial.harmonic_limit + 1,
            spec.settings.spatial.harmonic_limit < 2,
            count < 3,
            count % 2 == 0,
            stage.coefficients.frequency.attrs.get("units") != "Hz",
            not np.array_equal(
                frequencies, np.fft.fftfreq(count, spec.settings.time.time_step_seconds)
            ),
        )
    ):

        raise ValueError(
            "Degree-one inversion requires matching re-estimated odd FFT/frame inputs."
        )

    if not np.allclose(
        stage.coefficients.values[1 : count // 2 + 1],
        stage.coefficients.values[: count // 2 : -1].conj(),
        rtol=64 * sys.float_info.epsilon,
        atol=64 * sys.float_info.epsilon,
    ) or np.any(stage.coefficients.values[0].imag != 0):

        raise ValueError("Degree-one input spectrum must have conjugate symmetry and real DC.")

    values = response.values

    if (
        values.dims != ("frequency", "degree", "boundary", "component")
        or not np.array_equal(values.frequency.values, frequencies[1 : count // 2 + 1])
        or not np.array_equal(values.degree.values, stage.coefficients.degree.values[1:])
        or not np.isfinite(values.values).all()
        or np.any(values.sel(degree=1, boundary="load", component="k").values != 0)
    ):

        raise ValueError(
            "Response must cover exact positive frequencies/degrees with isomorphic k1=0."
        )

    if (
        not np.isfinite(stage.ewh_reference.water_density_kg_m3)
        or not np.isfinite(stage.ewh_reference.earth_density_kg_m3)
        or stage.ewh_reference.water_density_kg_m3 <= 0
        or stage.ewh_reference.earth_density_kg_m3 <= 0
    ):

        raise ValueError("Degree-one inversion requires finite positive density constants.")


def ocean_target(
    coefficients: xr.DataArray, factor: xr.DataArray, geometry: OceanGeometry
) -> NDArray[np.complex128]:
    """
    Synthesizes only degree-two-and-higher forcing on selected ocean points.
    """

    forcing = np.zeros_like(coefficients.values, dtype=np.complex128)
    forcing[:, 1:, :] = coefficients.values[:, 1:, :] * factor.values[None, :, None]
    forcing[:, :2, :] = 0
    grid = synthesis(forcing[None], geometry.latitudes, geometry.longitudes)[0]

    return np.asarray(grid.ravel()[geometry.points], dtype=np.complex128)


def response_factors(
    response: xr.DataArray, density_ratio: float
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Converts positive-degree loads into geoid and vertical displacement in mm.
    """

    denominator = (2 * response.degree + 1).astype(np.real(response.values).dtype)
    geoid_factor = 3 * density_ratio * (1 + response.sel(component="k", drop=True)) / denominator
    vertical_factor = 3 * density_ratio * response.sel(component="h", drop=True) / denominator

    return geoid_factor, vertical_factor


def solve_frequency(
    coefficients: xr.DataArray,
    response: xr.DataArray,
    geometry: OceanGeometry,
    density_ratio: float,
    budget: float,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.Dataset]:
    """
    Replaces degree one and returns EWH-compatible response products for one positive frequency.
    """

    result = coefficients.copy(deep=True)
    result.loc[{"degree": 1}] = 0
    geoid_factor, vertical_factor = response_factors(response, density_ratio)
    factor = geoid_factor - vertical_factor - 1
    solution, residual, singular = solve_ocean_system(
        np.column_stack(
            (
                -factor.sel(degree=1).item() * geometry.basis[:, 1:4],
                np.ones(geometry.areas.size),
            )
        ).astype(np.complex128),
        ocean_target(result, factor, geometry),
        geometry.areas,
        budget,
    )
    result.values[[0, 0, 1], [1, 1, 1], [0, 1, 1]] = solution[:3]

    geoid = xr.zeros_like(result)
    vertical = xr.zeros_like(result)
    geoid.loc[{"degree": response.degree.values}] = (
        result.sel(degree=response.degree) * geoid_factor
    )
    vertical.loc[{"degree": response.degree.values}] = (
        result.sel(degree=response.degree) * vertical_factor
    )
    diagnostics = xr.Dataset(
        {
            "solution": ("unknown", solution),
            "ocean_residual": ("point", residual),
            "singular_values": ("singular", singular),
            "rank": 4,
            "condition": singular[0] / singular[-1],
            "weighted_residual_norm": np.sqrt(
                np.sum(geometry.areas * abs(residual) ** 2) / geometry.areas.sum()
            ),
        }
    )

    return result, geoid, vertical, diagnostics


def invert_degree_one(
    stage: StageResult,
    response: LoveNumberResponse,
    selection: xr.Dataset,
    spec: RunSpec,
) -> StageResult:
    """
    Replaces supplied degree one serially, preserving higher degrees and recording all ocean solves.
    """

    validate_stage(stage, response, spec)
    geometry = ocean_geometry(selection, spec)
    coefficients = stage.coefficients.copy(deep=True)
    coefficients.loc[{"degree": 1}] = 0
    products = {
        "geoid": xr.zeros_like(coefficients),
        "vertical_displacement": xr.zeros_like(coefficients),
    }
    records = []

    for index in range(1, coefficients.sizes["frequency"] // 2 + 1):

        solved, geoid, vertical, diagnostics = solve_frequency(
            coefficients.isel(frequency=index, drop=True),
            response.values.isel(frequency=index - 1, drop=True).sel(boundary="load", drop=True),
            geometry,
            stage.ewh_reference.water_density_kg_m3 / stage.ewh_reference.earth_density_kg_m3,
            spec.settings.spatial.conditioning_relative_error_budget,
        )
        coefficients.values[index] = solved.values
        coefficients.values[-index] = solved.values.conj()

        for name, product in (("geoid", geoid), ("vertical_displacement", vertical)):

            products[name].values[index] = product.values
            products[name].values[-index] = product.values.conj()

        records.append(diagnostics.expand_dims(frequency=[coefficients.frequency.values[index]]))

    return StageResult(
        "degree_one",
        coefficients,
        assemble_diagnostics(
            stage.diagnostics,
            selection,
            geometry,
            products,
            complete_diagnostics(records, coefficients.frequency),
        ),
        stage.convention,
        stage.ewh_reference,
        stage.provenance,
    )


def assemble_diagnostics(
    previous: StageDiagnostics,
    selection: xr.Dataset,
    geometry: OceanGeometry,
    products: dict[str, xr.DataArray],
    diagnostics: xr.Dataset,
) -> StageDiagnostics:
    """
    Copies incoming diagnostics and attaches labelled solve products.
    """

    auxiliary = previous.auxiliary.copy(deep=True)

    for name, product in products.items():

        auxiliary[name] = product

    auxiliary["degree_one"] = (
        diagnostics.solution.isel(unknown=slice(0, 3))
        .rename(unknown="term")
        .assign_coords(term=["C10", "C11", "S11"])
    )
    auxiliary["ocean_uniform"] = diagnostics.solution.isel(unknown=3, drop=True)
    auxiliary["ocean_residual"] = diagnostics.ocean_residual.assign_coords(point=geometry.points)
    auxiliary.ocean_residual.attrs = {
        "units": "mm",
        "sign": "matrix @ solution - target",
    }
    auxiliary.ocean_uniform.attrs = {"units": "mm", "sign": "+1 fourth matrix column"}
    auxiliary.degree_one.attrs = {"units": "mm", "reference_frame": REFERENCE_FRAME}
    values = previous.values.copy(deep=True)

    for name in ("rank", "condition", "singular_values", "weighted_residual_norm"):

        values[name] = diagnostics[name]

    values["selected_area_m2"] = geometry.areas.sum()
    values["degree_one_solved"] = diagnostics.frequency != 0
    values["weighted_residual_norm"].attrs["units"] = "mm"
    masks = previous.masks.copy(deep=True)

    for name in selection:

        masks[name] = selection[name].copy(deep=True)

    masks.degree_one_selection.attrs.update(
        {
            "sha256": hashlib.sha256(masks.degree_one_selection.values.tobytes()).hexdigest(),
            "selected_area_m2": float(geometry.areas.sum()),
            "computed_from": "post-reestimation contemporary trend; supplied by trial producer",
        }
    )
    return StageDiagnostics(values, masks, auxiliary)


def complete_diagnostics(records: list[xr.Dataset], frequencies: xr.DataArray) -> xr.Dataset:
    """
    Mirrors positive solve diagnostics onto the full FFT, marking DC as unsolved zeros.
    """

    positive = xr.concat(records, dim="frequency")
    negative = positive.copy(deep=True).assign_coords(frequency=-positive.frequency)

    for name in ("solution", "ocean_residual"):

        negative[name] = negative[name].conj()

    dc = xr.zeros_like(positive.isel(frequency=[0])).assign_coords(frequency=[0.0])
    return xr.concat((dc, positive, negative), dim="frequency").sel(frequency=frequencies)


@dataclass(frozen=True)
class PackedOceanResult:
    """
    Transfers one corrected spectrum and compact dated auxiliaries, never residual spectra.
    """

    spectrum: OwnedSpectrum
    fields: xr.Dataset
    diagnostics: xr.Dataset


def invert_packed_degree_one(
    workspace: OwnedSpectrum,
    response_at: Callable[[np.ndarray], ResponseBatch],
    selection: xr.Dataset,
    spec: RunSpec,
    geometry: FourierGeometry,
    sampling: SamplingPlan,
    batches: BatchPolicy,
    reduce_history: Callable[[str, slice, np.ndarray], None] | None = None,
) -> PackedOceanResult:
    """
    Consumes an owned positive spectrum and retains only dated geoid, OBD and ocean residuals.
    """

    sampling.validate(geometry)
    check_convention(spec.convention)
    validate_packed_ocean_spec(spec, geometry)
    ocean = ocean_geometry(selection, spec)
    values = workspace.take()
    uniform, diagnostics = solve_packed_ocean(values, response_at, ocean, spec, geometry, batches)

    fields = sampled_ocean_fields(
        values, response_at, spec, geometry, sampling, batches, uniform, reduce_history
    )
    fields = (
        sampled_ocean_residual(fields, values, ocean, selection, spec, geometry, batches)
        if reduce_history is None
        else fields
    )
    return PackedOceanResult(OwnedSpectrum(values), fields, diagnostics)


def sampled_ocean_residual(
    fields: xr.Dataset,
    values: np.ndarray,
    ocean: OceanGeometry,
    selection: xr.Dataset,
    spec: RunSpec,
    geometry: FourierGeometry,
    batches: BatchPolicy,
) -> xr.Dataset:
    """
    Reconstructs the four-column residual with unsolved DC excluded before dated synthesis.
    """

    residual = np.empty((fields.sizes["date"], len(ocean.points)), np.float32)
    # Residual = uniform - synthesis(geoid - OBD - positive-degree load).
    difference = fields.geoid.values - fields.obd.values - fields["load"].values
    difference += values[0].real.reshape(difference.shape[1:]) / np.float32(geometry.sample_count)
    difference[:, 0, 0] = 0

    for block in batch_slices(fields.sizes["date"], batches.time_width):

        grid = synthesise_packed(
            difference[block].reshape(block.stop - block.start, -1),
            selection.lat,
            selection.lon,
            spec.convention,
            batches.time_width,
        )
        residual[block] = (
            fields.uniform.values[block, None] - grid.reshape(len(grid), -1)[:, ocean.points]
        )

    fields["residual"] = (("date", "point"), residual, {"units": "mm"})
    fields = fields.assign_coords(point=ocean.points).drop_vars("uniform")
    return fields


def checked_ocean_response(
    response_at: Callable[[np.ndarray], ResponseBatch],
    frequencies: np.ndarray,
    spec: RunSpec,
) -> xr.DataArray:
    """
    Requires exact selected responses and the declared isomorphic degree-one boundary.
    """

    response = response_at(frequencies)
    validate_response_batch(response, frequencies)

    if (
        response.selection != spec.inputs.response
        or response.selection.reference_frame != REFERENCE_FRAME
        or spec.convention.reference_frame != REFERENCE_FRAME
        or not np.array_equal(
            response.values.degree,
            np.arange(1, spec.settings.spatial.harmonic_limit + 1),
        )
        or np.any(response.values.sel(degree=1, boundary="load", component="k").values != 0)
    ):

        raise ValueError(
            "Packed ocean inversion requires matching isomorphic responses and degrees."
        )

    return response.values


def sampled_ocean_fields(
    values: np.ndarray,
    response_at: Callable[[np.ndarray], ResponseBatch],
    spec: RunSpec,
    geometry: FourierGeometry,
    sampling: SamplingPlan,
    batches: BatchPolicy,
    uniform: np.ndarray,
    reduce_history: Callable[[str, slice, np.ndarray], None] | None = None,
) -> xr.Dataset:
    """
    Recomputes bounded response factors to avoid retaining full geoid and OBD spectra.
    """

    output = {
        name: np.empty(
            (len(sampling.dates), (spec.settings.spatial.harmonic_limit + 1) ** 2),
            np.float32,
        )
        for name in (("load", "geoid", "obd") if reduce_history is None else ("load",))
    }

    for modes in batch_slices(
        (spec.settings.spatial.harmonic_limit + 1) ** 2, batches.harmonic_width
    ):

        temporal = inverse_block(values[:, modes], geometry, batches.harmonic_width)
        output["load"][:, modes] = sample_block(temporal, sampling, geometry)

        if reduce_history is not None:

            reduce_history("load", modes, temporal)
        del temporal

        for name, component in (("geoid", "k"), ("obd", "h")):

            temporal = inverse_block(
                ocean_response_spectrum(
                    values, response_at, spec, geometry, batches, modes, component
                ),
                geometry,
                batches.harmonic_width,
            )

            if reduce_history is None:

                output[name][:, modes] = sample_block(temporal, sampling, geometry)

            if reduce_history is not None:

                reduce_history(name, modes, temporal)
            del temporal

    side = spec.settings.spatial.harmonic_limit + 1
    fields = xr.Dataset(
        {
            name: (
                ("date", "packed_row", "packed_col"),
                data.reshape(len(sampling.dates), side, side),
                {"units": "mm"},
            )
            for name, data in output.items()
        },
        coords={
            "date": sampling.dates,
            "packed_row": np.arange(side),
            "packed_col": np.arange(side),
        },
    )

    if reduce_history is None:

        fields["uniform"] = (
            "date",
            sample_block(inverse_block(uniform, geometry, 1), sampling, geometry)[:, 0],
        )
    return fields


def solve_packed_ocean(
    values: np.ndarray,
    response_at: Callable[[np.ndarray], ResponseBatch],
    ocean: OceanGeometry,
    spec: RunSpec,
    geometry: FourierGeometry,
    batches: BatchPolicy,
) -> tuple[np.ndarray, xr.Dataset]:
    """
    Replaces degree one in one owned spectrum and reduces each frequency's residual immediately.
    """

    modes = (spec.settings.spatial.harmonic_limit + 1) ** 2

    if values.shape != (len(geometry.frequencies), modes):

        raise ValueError("Packed ocean spectrum must match the complete Fourier geometry.")

    for block in batch_slices(len(values), batches.frequency_width):

        validate_spectral_batch(
            SpectralBatch(block.start, block.stop, 0, modes, values[block]),
            geometry,
            modes,
        )

    values[:, mode_indices(spec.settings.spatial.harmonic_limit)[:, 1] == 1] = 0
    uniform = np.zeros((len(values), 1), np.complex64)
    diagnostics = xr.Dataset(
        {
            "rank": ("positive_frequency", np.full(len(values) - 1, 4, np.int64)),
            "condition": ("positive_frequency", np.empty(len(values) - 1, np.float32)),
            "weighted_residual_norm": (
                "positive_frequency",
                np.empty(len(values) - 1, np.float32),
            ),
        },
        coords={"positive_frequency": geometry.frequencies[1:]},
    )

    for block in batch_slices(len(values) - 1, batches.frequency_width):

        response = checked_ocean_response(response_at, geometry.frequencies[1:][block], spec)

        for index in range(block.start + 1, block.stop + 1):

            corrected, uniform[index, 0], condition, norm = solve_packed_frequency(
                values[index : index + 1],
                response.isel(frequency=index - block.start - 1, drop=True),
                ocean,
                spec,
            )
            values[index] = corrected[0]
            diagnostics.condition.values[index - 1] = condition
            diagnostics.weighted_residual_norm.values[index - 1] = norm

    return uniform, diagnostics


def solve_packed_frequency(
    packed: np.ndarray, response: xr.DataArray, ocean: OceanGeometry, spec: RunSpec
) -> tuple[np.ndarray, complex, float, float]:
    """
    Solves the same weighted four-column equation using one complex64 spatial sample.
    """

    rectangular = unpack_block(packed, spec.settings.spatial.harmonic_limit, 1)[0]
    geoid, vertical = response_factors(
        response.sel(boundary="load", drop=True),
        spec.inputs.selected_ewh_reference.water_density_kg_m3
        / spec.inputs.selected_ewh_reference.earth_density_kg_m3,
    )
    factor = (geoid - vertical - 1).values.astype(np.complex64)
    forcing = rectangular.copy()
    forcing[:, 1:, :] *= factor[None, :, None]
    forcing[:, :2, :] = 0
    target = synthesis(forcing[None], ocean.latitudes, ocean.longitudes)[0]
    solution, residual, singular = solve_ocean_system(
        np.column_stack((-factor[0] * ocean.basis[:, 1:4], np.ones(len(ocean.areas)))).astype(
            np.complex64
        ),
        target.ravel()[ocean.points],
        ocean.areas,
        spec.settings.spatial.conditioning_relative_error_budget,
    )
    rectangular[[0, 0, 1], [1, 1, 1], [0, 1, 1]] = solution[:3]
    return (
        pack_block(rectangular[None], 1),
        complex(solution[3]),
        float(singular[0] / singular[-1]),
        float(np.sqrt(np.sum(ocean.areas * abs(residual) ** 2) / ocean.areas.sum())),
    )


def ocean_response_spectrum(
    values: np.ndarray,
    response_at: Callable[[np.ndarray], ResponseBatch],
    spec: RunSpec,
    geometry: FourierGeometry,
    batches: BatchPolicy,
    modes: slice,
    component: str,
) -> np.ndarray:
    """
    Recomputes one bounded harmonic response spectrum with explicit zero DC and degree zero.
    """

    auxiliary = np.zeros((len(values), modes.stop - modes.start), np.complex64)
    degrees = mode_indices(spec.settings.spatial.harmonic_limit)[modes, 1]
    positive = degrees > 0

    for block in batch_slices(len(values) - 1, batches.frequency_width):

        response = checked_ocean_response(response_at, geometry.frequencies[1:][block], spec)
        factor = (
            3
            * spec.inputs.selected_ewh_reference.water_density_kg_m3
            / spec.inputs.selected_ewh_reference.earth_density_kg_m3
            * (
                response.sel(boundary="load", component=component).values
                + (1 if component == "k" else 0)
            )
            / (2 * response.degree.values + 1).astype(np.float32)
        ).astype(np.complex64)
        auxiliary[block.start + 1 : block.stop + 1, positive] = (
            values[block.start + 1 : block.stop + 1, modes][:, positive]
            * factor[:, degrees[positive] - 1]
        )

    return auxiliary


def validate_packed_ocean_spec(spec: RunSpec, geometry: FourierGeometry) -> None:
    """
    Requires positive densities and compatible physical geometry and harmonic reference.
    """

    reference = spec.inputs.selected_ewh_reference

    if any(
        (
            spec.settings.spatial.harmonic_limit < 2,
            spec.settings.time.time_step_seconds != geometry.time_step_seconds,
            reference.reference_frame != spec.convention.reference_frame,
            not np.isfinite(reference.water_density_kg_m3),
            not np.isfinite(reference.earth_density_kg_m3),
            reference.water_density_kg_m3 <= 0,
            reference.earth_density_kg_m3 <= 0,
        )
    ):

        raise ValueError(
            "Packed ocean inversion requires matching geometry and positive densities."
        )
