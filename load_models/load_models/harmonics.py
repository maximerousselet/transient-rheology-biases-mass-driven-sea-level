"""
Transforms real four-pi EWH harmonics using area-weighted finite-grid projection.
"""

import hashlib
import sys

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .contracts import EwhReference, HarmonicConvention, validate_harmonics
from .packing import pack_block, unpack_block
from .regular_harmonics import analysis, associated_polynomials, regular_grid, synthesis

__all__ = [
    "synthesise_packed",
    "analyse_packed",
    "analyse_irregular_packed",
    "analyse_grid",
    "analyse_regular_grid",
    "synthesise_grid",
    "convert_ewh_reference",
    "ewh_stokes_factor",
    "harmonic_basis",
    "cell_areas",
    "select_ocean",
    "validate_grid",
    "check_convention",
    "associated_polynomials",
    "fit_harmonics",
]


def validate_grid(latitudes: xr.DataArray, longitudes: xr.DataArray) -> None:
    """
    Rejects nonfinite coordinates, repeated meridians and unsupported latitude ranges.
    """

    for coordinate, dimension in ((latitudes, "lat"), (longitudes, "lon")):

        values = np.asarray(coordinate.values, dtype=float)

        if coordinate.dims != (dimension,) or values.size == 0 or not np.isfinite(values).all():

            raise ValueError("Grid coordinates must be finite, nonempty lat/lon vectors.")

        unique = np.unique(values if dimension == "lat" else np.mod(values, 360))

        if unique.size != values.size:

            raise ValueError("Grid coordinates must not repeat latitudes or meridians.")

    if np.any(np.abs(latitudes.values) > 90):

        raise ValueError("Latitudes must be in [-90, 90] degrees.")


def harmonic_basis(
    latitudes: xr.DataArray, longitudes: xr.DataArray, harmonic_limit: int
) -> tuple[NDArray[np.float64], tuple[tuple[int, int, int], ...]]:
    """
    Builds valid C/S columns by stable normalized associated-Legendre recurrence.
    """

    validate_grid(latitudes, longitudes)

    if (
        isinstance(harmonic_limit, bool)
        or not isinstance(harmonic_limit, int)
        or harmonic_limit < 0
    ):

        raise ValueError("Harmonic limit must be a nonnegative integer.")

    latitude, longitude = np.meshgrid(
        np.deg2rad(latitudes.values), np.deg2rad(longitudes.values), indexing="ij"
    )
    polynomials = associated_polynomials(latitude, harmonic_limit)
    columns = []
    indices = []

    for degree in range(harmonic_limit + 1):

        for order in range(degree + 1):

            polynomial = polynomials[degree, order]
            columns.append((polynomial * np.cos(order * longitude)).ravel())
            indices.append((0, degree, order))

            if order:

                columns.append((polynomial * np.sin(order * longitude)).ravel())
                indices.append((1, degree, order))

    return np.stack(columns, axis=1), tuple(indices)


def cell_areas(
    latitudes: xr.DataArray, longitudes: xr.DataArray, earth_radius_m: float
) -> xr.DataArray:
    """
    Integrates global midpoint latitude bands and cyclic longitude cells exactly in area.
    """

    validate_grid(latitudes, longitudes)

    if not np.isfinite(earth_radius_m) or earth_radius_m <= 0:

        raise ValueError("Earth radius must be positive and finite.")

    latitude_order = np.argsort(latitudes.values)
    sorted_latitudes = np.deg2rad(np.asarray(latitudes.values[latitude_order], dtype=float))
    edges = np.concatenate(
        ([-np.pi / 2], (sorted_latitudes[:-1] + sorted_latitudes[1:]) / 2, [np.pi / 2])
    )
    bands = np.diff(np.sin(edges))[np.argsort(latitude_order)]
    longitude_order = np.argsort(np.mod(longitudes.values, 360))
    sorted_longitudes = np.deg2rad(
        np.mod(np.asarray(longitudes.values[longitude_order], dtype=float), 360)
    )
    gaps = np.diff(np.concatenate((sorted_longitudes, [sorted_longitudes[0] + 2 * np.pi])))
    widths = np.asarray((gaps + np.roll(np.asarray(gaps, dtype=float), 1)) / 2, dtype=float)[
        np.argsort(longitude_order)
    ]

    return xr.DataArray(
        earth_radius_m**2 * bands[:, None] * widths[None, :],
        dims=("lat", "lon"),
        coords={"lat": latitudes.values, "lon": longitudes.values},
        attrs={"units": "m2", "geometry": "global midpoint bands; cyclic longitude"},
    )


def check_convention(convention: HarmonicConvention) -> None:
    """
    Enforces the implemented normalization, phase, longitude and mass conventions.
    """

    if (
        convention.normalization != "4pi"
        or convention.condon_shortley_phase
        or convention.longitude_direction != "east"
        or convention.mass_convention not in ("preserve", "zero")
        or not convention.reference_frame
    ):

        raise ValueError("Unsupported or undeclared harmonic convention.")


def synthesise_grid(
    coefficients: xr.DataArray,
    latitudes: xr.DataArray,
    longitudes: xr.DataArray,
    convention: HarmonicConvention,
) -> xr.DataArray:
    """
    Synthesizes time or spectral EWH without including invalid rectangular coefficients.
    """

    check_convention(convention)
    domain = "frequency" if "frequency" in coefficients.dims else "time"
    validate_harmonics(coefficients, domain)
    validate_grid(latitudes, longitudes)
    source = coefficients.values.copy()

    if convention.mass_convention == "zero":

        source[:, 0, 0, 0] = 0

    values = synthesis(source, latitudes.values, longitudes.values)

    return xr.DataArray(
        values,
        dims=(domain, "lat", "lon"),
        coords={
            domain: coefficients[domain],
            "lat": latitudes.values,
            "lon": longitudes.values,
        },
        attrs={"units": "mm", "harmonic_limit": coefficients.sizes["degree"] - 1},
    )


def fit_harmonics(
    matrix: NDArray[np.float64], weights: NDArray[np.float64], field: xr.DataArray
) -> tuple[NDArray[np.float64] | NDArray[np.complex128], dict[str, float | int]]:
    """
    Solves the weighted system and enforces rank and a declared numerical error budget.
    """

    observations = (
        np.asarray(
            field.values,
            dtype=np.complex128 if field.dims[0] == "frequency" else np.float64,
        )
        .reshape(field.shape[0], -1)
        .T
    )
    weighted = weights[:, None] * matrix
    packed, _, rank, singular = np.linalg.lstsq(
        weighted, weights[:, None] * observations, rcond=None
    )

    if rank != matrix.shape[1]:

        raise np.linalg.LinAlgError("Quadrature grid cannot resolve the requested harmonic limit.")

    condition = float(singular[0] / singular[-1])
    error_budget = field.attrs.get("conditioning_relative_error_budget")

    if error_budget is not None:

        if not np.isfinite(float(error_budget)) or float(error_budget) <= 0:

            raise ValueError("Conditioning relative error budget must be finite and positive.")

        if condition * sys.float_info.epsilon > float(error_budget):

            raise np.linalg.LinAlgError(
                "Quadrature conditioning exceeds the declared error budget."
            )

    residual = observations - matrix @ packed
    rms = float(np.max(np.sqrt(np.sum(weights[:, None] ** 2 * np.abs(residual) ** 2, axis=0))))

    return packed, {
        "rank": int(rank),
        "condition": condition,
        "projection_rank": int(rank),
        "projection_condition": condition,
        "projection_rms_mm": rms,
    }


def analyse_grid(
    field: xr.DataArray,
    cell_area_m2: xr.DataArray,
    harmonic_limit: int,
    convention: HarmonicConvention,
) -> xr.DataArray:
    """
    Fits area-weighted harmonics, recording numerical rank, conditioning and projection error.
    """

    check_convention(convention)

    if (
        field.dims not in (("time", "lat", "lon"), ("frequency", "lat", "lon"))
        or field.attrs.get("units") != "mm"
    ):

        raise ValueError("Fields must have time/frequency, lat, lon dimensions and mm units.")

    if cell_area_m2.dims != ("lat", "lon") or cell_area_m2.attrs.get("units") != "m2":

        raise ValueError("Cell areas must have lat/lon dimensions and m2 units.")

    xr.align(field, cell_area_m2, join="exact")

    if (
        not np.isfinite(field.values).all()
        or not np.isfinite(cell_area_m2.values).all()
        or np.any(cell_area_m2.values <= 0)
    ):

        raise ValueError("Fields must be finite and cell areas finite and positive.")

    if field.shape[0] == 0 or (field.dims[0] == "time" and np.iscomplexobj(field.values)):

        raise ValueError("Projection requires nonempty samples and real time-domain fields.")

    validate_grid(field.lat, field.lon)

    if (
        isinstance(harmonic_limit, bool)
        or not isinstance(harmonic_limit, int)
        or harmonic_limit < 0
    ):

        raise ValueError("Harmonic limit must be a nonnegative integer.")

    if regular_grid(field.lon.values, cell_area_m2.values, harmonic_limit):

        return analyse_regular_grid(field, cell_area_m2, harmonic_limit, convention)

    matrix, indices = harmonic_basis(field.lat, field.lon, harmonic_limit)
    weights = np.sqrt(cell_area_m2.values.ravel() / cell_area_m2.values.sum())
    packed, diagnostics = fit_harmonics(matrix, weights, field)
    values = np.zeros(
        (field.shape[0], 2, harmonic_limit + 1, harmonic_limit + 1), dtype=packed.dtype
    )

    for column, (cs, degree, order) in enumerate(indices):

        values[:, cs, degree, order] = packed[column]

    diagnostics["removed_c00_max_mm"] = 0.0

    if convention.mass_convention == "zero":

        diagnostics["removed_c00_max_mm"] = float(np.max(np.abs(values[:, 0, 0, 0])))
        values[:, 0, 0, 0] = 0
        packed[0] = 0
        diagnostics["projection_rms_mm"] = float(
            np.max(
                np.sqrt(
                    np.sum(
                        weights[:, None] ** 2
                        * np.abs(field.values.reshape(field.shape[0], -1).T - matrix @ packed) ** 2,
                        axis=0,
                    )
                )
            )
        )

    return xr.DataArray(
        values,
        dims=(field.dims[0], "cs", "degree", "order"),
        coords={
            field.dims[0]: field[field.dims[0]],
            "cs": ["C", "S"],
            "degree": np.arange(harmonic_limit + 1),
            "order": np.arange(harmonic_limit + 1),
        },
        attrs={
            "units": "mm",
            **diagnostics,
        },
    )


def ewh_stokes_factor(reference: EwhReference, degrees: xr.DataArray) -> xr.DataArray:
    """
    Returns mm per dimensionless Stokes coefficient; degree zero uses no Love number.
    """

    constants = (
        reference.earth_radius_m,
        reference.earth_density_kg_m3,
        reference.water_density_kg_m3,
    )

    if not all(np.isfinite(value) and value > 0 for value in constants):

        raise ValueError("EWH conversion constants must be finite and positive.")

    potential = reference.load_potential

    if (
        potential.dims != ("degree",)
        or "degree" not in potential.coords
        or not potential.degree.to_index().is_unique
    ):

        raise ValueError("Load potential must have unique labelled degrees.")

    positive = degrees.where(degrees > 0, drop=True)

    if not np.isin(positive.values, potential.degree.values).all():

        raise ValueError("EWH reference does not cover all positive degrees.")

    denominator = 1 + potential.sel(degree=positive)

    if not np.isfinite(denominator.values).all() or np.any(
        np.abs(denominator.values) <= sys.float_info.epsilon
    ):

        raise ValueError("EWH conversion has invalid or singular Love-number denominators.")

    if np.any(np.imag(denominator.values) != 0):

        raise ValueError("An EWH elastic reference must be real.")

    scale = (
        reference.earth_radius_m
        * reference.earth_density_kg_m3
        * 1000
        / (3 * reference.water_density_kg_m3)
    )
    result = xr.DataArray(
        np.ones(degrees.size) * scale, dims="degree", coords={"degree": degrees.values}
    )
    result.loc[{"degree": positive.values}] = scale * (2 * positive + 1) / denominator.real

    return result


def convert_ewh_reference(
    coefficients: xr.DataArray, source: EwhReference, target: EwhReference
) -> xr.DataArray:
    """
    Reconciles positive-degree EWH references through dimensionless Stokes, preserving C00.
    """

    validate_harmonics(coefficients, "frequency" if "frequency" in coefficients.dims else "time")

    if source.reference_frame != target.reference_frame:

        raise ValueError("EWH reference conversion cannot change the reference frame.")

    factor = ewh_stokes_factor(target, coefficients.degree) / ewh_stokes_factor(
        source, coefficients.degree
    )
    factor.loc[{"degree": 0}] = 1
    result = coefficients * factor
    result.attrs = coefficients.attrs.copy()

    return result


def select_ocean(
    contemporary_trend: xr.DataArray,
    ocean: xr.DataArray,
    cell_area_m2: xr.DataArray,
    threshold_mm_per_year: float = 12.0,
    ocean_buffered: xr.DataArray | None = None,
) -> xr.Dataset:
    """
    Freezes strict trend-threshold ocean selection and records its exact mask hash and area.
    """

    if (
        contemporary_trend.dims != ("lat", "lon")
        or ocean.dims != ("lat", "lon")
        or ocean.dtype != bool
    ):

        raise ValueError("Trend and Boolean ocean mask must use lat/lon dimensions.")

    xr.align(contemporary_trend, ocean, cell_area_m2, join="exact")

    if (
        contemporary_trend.attrs.get("units") != "mm yr-1"
        or not np.isfinite(contemporary_trend.values).all()
    ):

        raise ValueError("Selection requires finite contemporary trends in mm yr-1.")

    if not np.isfinite(threshold_mm_per_year) or threshold_mm_per_year <= 0:

        raise ValueError("Selection threshold must be finite and positive.")

    if (
        cell_area_m2.dims != ("lat", "lon")
        or cell_area_m2.attrs.get("units") != "m2"
        or not np.isfinite(cell_area_m2.values).all()
        or np.any(cell_area_m2.values <= 0)
    ):

        raise ValueError("Selection requires finite positive cell areas in m2.")

    eligible = ocean if ocean_buffered is None else ocean_buffered
    xr.align(ocean, eligible, join="exact")

    if eligible.dtype != bool or bool((eligible & ~ocean).any()):

        raise ValueError("Buffered ocean must be a Boolean subset of geographic ocean.")

    selected = eligible & (np.abs(contemporary_trend) < threshold_mm_per_year)
    area = float(cell_area_m2.where(selected, 0).sum())

    if area <= 0:

        raise ValueError("Ocean selection is empty.")

    selected.attrs = {
        "threshold_mm_per_year": threshold_mm_per_year,
        "sha256": hashlib.sha256(selected.values.tobytes()).hexdigest(),
        "selected_area_m2": area,
    }

    return xr.Dataset(
        {
            "ocean": ocean.copy(deep=True),
            "leakage_selection": selected,
            "cell_area_m2": cell_area_m2.copy(deep=True),
        }
    )


def analyse_regular_grid(
    field: xr.DataArray, areas: xr.DataArray, limit: int, convention: HarmonicConvention
) -> xr.DataArray:
    """
    Wraps separated least squares with the public mass and labelled-array contracts.
    """

    budget = field.attrs.get("conditioning_relative_error_budget")
    values, diagnostics = analysis(
        np.asarray(
            field.values,
            dtype=np.complex128 if field.dims[0] == "frequency" else np.float64,
        ),
        field.lat.values,
        field.lon.values,
        areas.values,
        limit,
        None if budget is None else float(budget),
    )
    diagnostics["removed_c00_max_mm"] = 0.0

    if convention.mass_convention == "zero":

        diagnostics["removed_c00_max_mm"] = float(np.max(abs(values[:, 0, 0, 0])))
        values[:, 0, 0, 0] = 0
        residual = field.values - synthesis(values, field.lat.values, field.lon.values)
        diagnostics["projection_rms_mm"] = float(
            np.max(
                np.sqrt(np.sum(abs(residual) ** 2 * areas.values, axis=(1, 2)) / float(areas.sum()))
            )
        )

    return xr.DataArray(
        values,
        dims=(field.dims[0], "cs", "degree", "order"),
        coords={
            field.dims[0]: field[field.dims[0]],
            "cs": ["C", "S"],
            "degree": np.arange(limit + 1),
            "order": np.arange(limit + 1),
        },
        attrs={"units": "mm", **diagnostics},
    )


def synthesise_packed(
    values: np.ndarray,
    latitudes: xr.DataArray,
    longitudes: xr.DataArray,
    convention: HarmonicConvention,
    max_samples: int,
) -> np.ndarray:
    """
    Borrows a bounded packed block and returns its native grid without precision promotion.
    """

    check_convention(convention)
    validate_grid(latitudes, longitudes)
    limit = int(np.sqrt(values.shape[1])) - 1
    rectangular = unpack_block(values, limit, max_samples)

    if convention.mass_convention == "zero":

        rectangular[:, 0, 0, 0] = 0

    return synthesis(rectangular, latitudes.values, longitudes.values)


def analyse_packed(
    field: np.ndarray,
    areas: xr.DataArray,
    harmonic_limit: int,
    convention: HarmonicConvention,
    max_samples: int,
    error_budget: float,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """
    Projects a caller-bounded native-grid block into single-precision packed harmonics.
    """

    check_convention(convention)
    validate_grid(areas.lat, areas.lon)

    if any(
        (
            field.ndim != 3,
            not 0 < len(field) <= max_samples,
            field.shape[1:] != areas.shape,
            field.dtype not in (np.dtype("float32"), np.dtype("complex64")),
            not np.isfinite(field).all(),
            areas.dims != ("lat", "lon"),
            areas.attrs.get("units") != "m2",
            not np.isfinite(areas.values).all(),
            np.any(areas.values <= 0),
            not np.isfinite(error_budget),
            error_budget <= 0,
            harmonic_limit < 0,
        )
    ):

        raise ValueError("Packed projection requires bounded single-precision fields and areas.")

    if regular_grid(areas.lon.values, areas.values, harmonic_limit):

        values, diagnostics = analysis(
            field,
            areas.lat.values,
            areas.lon.values,
            areas.values,
            harmonic_limit,
            error_budget,
        )

    else:

        values, diagnostics = analyse_irregular_packed(field, areas, harmonic_limit, error_budget)

    diagnostics["removed_c00_max_mm"] = 0.0

    if convention.mass_convention == "zero":

        diagnostics["removed_c00_max_mm"] = float(np.max(abs(values[:, 0, 0, 0])))
        values[:, 0, 0, 0] = 0

    residual = field - synthesis(values, areas.lat.values, areas.lon.values)
    diagnostics["projection_rms_mm"] = float(
        np.max(np.sqrt(np.sum(abs(residual) ** 2 * areas.values, axis=(1, 2)) / areas.values.sum()))
    )
    return pack_block(values, max_samples), diagnostics


def analyse_irregular_packed(
    field: np.ndarray, areas: xr.DataArray, harmonic_limit: int, error_budget: float
) -> tuple[np.ndarray, dict[str, float | int]]:
    """
    Keeps the existing weighted dense fallback for bounded irregular-grid blocks.
    """

    matrix, indices = harmonic_basis(areas.lat, areas.lon, harmonic_limit)
    matrix = matrix.astype(np.real(field).dtype)
    weights = np.sqrt(areas.values.ravel() / areas.values.sum()).astype(np.real(field).dtype)
    fitted, _, rank, singular = np.linalg.lstsq(
        weights[:, None] * matrix, weights[:, None] * field.reshape(len(field), -1).T, rcond=None
    )
    condition = float(singular[0] / singular[-1])

    if (
        rank != len(indices)
        or condition * float(np.spacing(np.real(field).dtype.type(1))) > error_budget
    ):

        raise np.linalg.LinAlgError("Packed spatial projection fails rank or conditioning.")

    values = np.zeros((len(field), 2, harmonic_limit + 1, harmonic_limit + 1), dtype=field.dtype)

    for column, index in enumerate(indices):

        values[:, index[0], index[1], index[2]] = fitted[column]

    return values, {"rank": int(rank), "condition": condition}
