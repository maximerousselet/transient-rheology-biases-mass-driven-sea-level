"""
Transforms regular global grids by longitude separation and area-weighted latitude solves.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "associated_polynomials",
    "regular_grid",
    "synthesis",
    "analysis",
    "LatitudeGeometry",
    "solve_latitude_order",
    "geometry_scope",
    "TransformGeometryCache",
    "LatitudeOrder",
    "SynthesisOrder",
    "coordinate_key",
    "synthesis_key",
    "geometry_polynomials",
    "synthesis_geometry",
    "latitude_geometry",
    "prepare_latitude_order",
    "readonly",
]

type CoordinateKey = tuple[str, tuple[int, ...], bytes]
type LatitudeKey = tuple[CoordinateKey, int]
type SynthesisKey = tuple[LatitudeKey, CoordinateKey, str]
type AnalysisKey = tuple[SynthesisKey, CoordinateKey]


@dataclass(frozen=True)
class SynthesisOrder:
    """
    Retains separated latitude and longitude factors at one working precision.
    """

    basis: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray


@dataclass(frozen=True)
class LatitudeOrder:
    """
    Retains immutable analysis geometry without factoring its least-squares matrix.
    """

    basis: np.ndarray
    angular: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class LatitudeGeometry:
    """
    Retains the small latitude basis and weights shared by orthogonal longitude orders.
    """

    polynomials: dict[tuple[int, int], NDArray[np.float64]]
    weights: np.ndarray
    longitude: np.ndarray
    limit: int
    orders: tuple[LatitudeOrder, ...] = ()


@dataclass
class TransformGeometryCache:
    """
    Owns only separated spatial metadata for one numerical pipeline invocation.
    """

    polynomials: dict[LatitudeKey, dict[tuple[int, int], NDArray[np.float64]]] = dataclass_field(
        default_factory=dict
    )
    synthesis: dict[SynthesisKey, tuple[SynthesisOrder, ...]] = dataclass_field(
        default_factory=dict
    )
    analysis: dict[AnalysisKey, LatitudeGeometry] = dataclass_field(default_factory=dict)


GEOMETRY: ContextVar[TransformGeometryCache | None] = ContextVar("transform_geometry", default=None)


@contextmanager
def geometry_scope() -> Iterator[TransformGeometryCache]:
    """
    Reuses immutable spatial geometry within one run and restores the caller's scope on exit.
    """

    cache = TransformGeometryCache()
    token = GEOMETRY.set(cache)

    try:

        yield cache

    finally:

        GEOMETRY.reset(token)


def coordinate_key(values: np.ndarray) -> CoordinateKey:
    """
    Distinguishes coordinate values, shapes and dtypes without borrowing mutable inputs.
    """

    return values.dtype.str, values.shape, values.tobytes()


def synthesis_key(
    latitudes: np.ndarray, longitudes: np.ndarray, limit: int, precision: np.dtype
) -> SynthesisKey:
    """
    Identifies the exact quadrature coordinates, truncation and real working precision.
    """

    return (coordinate_key(latitudes), limit), coordinate_key(longitudes), precision.str


def readonly(values: np.ndarray) -> np.ndarray:
    """
    Freezes a newly owned geometry array before sharing it with transform consumers.
    """

    values.setflags(write=False)
    return values


def geometry_polynomials(
    latitudes: np.ndarray, limit: int
) -> dict[tuple[int, int], NDArray[np.float64]]:
    """
    Prepares normalized latitude recurrences once per exact latitude vector and limit.
    """

    cache = GEOMETRY.get()
    key = coordinate_key(latitudes), limit

    if cache is not None and key in cache.polynomials:

        return cache.polynomials[key]

    polynomials = associated_polynomials(np.deg2rad(latitudes), limit)

    for values in polynomials.values():

        readonly(values)

    if cache is not None:

        cache.polynomials[key] = polynomials

    return polynomials


def synthesis_geometry(
    latitudes: np.ndarray, longitudes: np.ndarray, limit: int, precision: np.dtype
) -> tuple[SynthesisOrder, ...]:
    """
    Prepares bounded separated factors without retaining a point-by-mode matrix.
    """

    cache = GEOMETRY.get()
    key = synthesis_key(latitudes, longitudes, limit, precision)

    if cache is not None and key in cache.synthesis:

        return cache.synthesis[key]

    polynomials = geometry_polynomials(latitudes, limit)
    longitude = np.deg2rad(longitudes)
    orders = tuple(
        SynthesisOrder(
            readonly(
                np.stack([polynomials[degree, order] for degree in range(order, limit + 1)]).astype(
                    precision
                )
            ),
            readonly(np.cos(order * longitude).astype(precision)),
            readonly(np.sin(order * longitude).astype(precision)),
        )
        for order in range(limit + 1)
    )

    if cache is not None:

        cache.synthesis[key] = orders

    return orders


def prepare_latitude_order(
    geometry: LatitudeGeometry, order: int, precision: np.dtype
) -> LatitudeOrder:
    """
    Prepares one order's original least-squares geometry without changing its objective.
    """

    basis = np.stack(
        [geometry.polynomials[degree, order] for degree in range(order, geometry.limit + 1)],
        axis=1,
    ).astype(precision)
    angular = (
        np.ones((geometry.longitude.size, 1))
        if order == 0
        else np.stack(
            [2 * np.cos(order * geometry.longitude), 2 * np.sin(order * geometry.longitude)],
            axis=1,
        )
    ).astype(precision)
    return LatitudeOrder(
        readonly(basis), readonly(angular), readonly(geometry.weights.astype(precision))
    )


def latitude_geometry(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    areas: np.ndarray,
    limit: int,
    precision: np.dtype,
) -> LatitudeGeometry:
    """
    Reuses exact weighted latitude and angular geometry across analysis batches and trials.
    """

    weights = np.sqrt(areas.sum(axis=1) / areas.sum())
    cache = GEOMETRY.get()
    key = synthesis_key(latitudes, longitudes, limit, precision), coordinate_key(weights)

    if cache is not None and key in cache.analysis:

        return cache.analysis[key]

    geometry = LatitudeGeometry(
        geometry_polynomials(latitudes, limit),
        readonly(weights),
        readonly(np.deg2rad(longitudes)),
        limit,
    )
    geometry = replace(
        geometry,
        orders=tuple(
            prepare_latitude_order(geometry, order, precision) for order in range(limit + 1)
        ),
    )

    if cache is not None:

        cache.analysis[key] = geometry

    return geometry


def associated_polynomials(
    latitude: NDArray[np.float64], harmonic_limit: int
) -> dict[tuple[int, int], NDArray[np.float64]]:
    """
    Computes normalized Legendre values without factorial overflow or Condon-Shortley phase.
    """

    sine = np.sin(latitude)
    cosine = np.cos(latitude)
    # Normalize each recurrence step to avoid factorial overflow at mission truncations.
    polynomials: dict[tuple[int, int], NDArray[np.float64]] = {(0, 0): np.ones_like(sine)}

    for order in range(harmonic_limit + 1):

        if order:

            factor = np.sqrt(3.0) if order == 1 else np.sqrt((2 * order + 1) / (2 * order))
            polynomials[order, order] = factor * cosine * polynomials[order - 1, order - 1]

        if order < harmonic_limit:

            polynomials[order + 1, order] = (
                np.sqrt(2 * order + 3) * sine * polynomials[order, order]
            )

        for degree in range(order + 2, harmonic_limit + 1):

            first = np.sqrt((4 * degree**2 - 1) / (degree**2 - order**2))
            second = np.sqrt(((degree - 1) ** 2 - order**2) / (4 * (degree - 1) ** 2 - 1))
            polynomials[degree, order] = first * (
                sine * polynomials[degree - 1, order] - second * polynomials[degree - 2, order]
            )

    return polynomials


def regular_grid(longitudes: np.ndarray, areas: np.ndarray, limit: int) -> bool:
    """
    Recognizes complete uniformly spaced longitude rings with separable latitude areas.
    """

    if longitudes.size <= 2 * limit or areas.shape[1] != longitudes.size:

        return False

    widths = np.mod(np.diff(np.r_[longitudes, longitudes[0]]), 360)
    backwards = np.mod(-np.diff(np.r_[longitudes, longitudes[0]]), 360)

    return bool(
        (
            np.allclose(widths, 360 / longitudes.size, rtol=0, atol=1e-10)
            or np.allclose(backwards, 360 / longitudes.size, rtol=0, atol=1e-10)
        )
        and np.allclose(areas, areas[:, :1], rtol=1e-12, atol=0)
    )


def synthesis(values: np.ndarray, latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    """
    Synthesizes rectangular C/S coefficients without allocating a point-by-mode basis.
    """

    values = np.asarray(values)

    if values.dtype not in (np.dtype("float32"), np.dtype("complex64")):

        values = values.astype(np.complex128 if np.iscomplexobj(values) else np.float64, copy=False)

    limit = values.shape[2] - 1
    orders = synthesis_geometry(latitudes, longitudes, limit, np.real(values).dtype)
    result = np.zeros((values.shape[0], latitudes.size, longitudes.size), dtype=values.dtype)

    for order, geometry in enumerate(orders):

        cosine = values[:, 0, order:, order] @ geometry.basis
        result += cosine[:, :, None] * geometry.cosine

        if order:

            sine = values[:, 1, order:, order] @ geometry.basis
            result += sine[:, :, None] * geometry.sine

    return result


def solve_latitude_order(
    field: np.ndarray, geometry: LatitudeGeometry, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solves both sine/cosine latitude blocks with one shared least-squares factorization.
    """

    prepared = (
        geometry.orders[order]
        if geometry.orders and geometry.orders[order].basis.dtype == np.real(field).dtype
        else prepare_latitude_order(geometry, order, np.real(field).dtype)
    )
    observed = np.transpose(field @ prepared.angular / geometry.longitude.size, (1, 0, 2))
    fitted, _, rank, singular = np.linalg.lstsq(
        prepared.weights[:, None] * prepared.basis,
        prepared.weights[:, None] * observed.reshape(field.shape[1], -1),
        rcond=None,
    )

    if rank != prepared.basis.shape[1]:

        raise np.linalg.LinAlgError("Latitude quadrature cannot resolve all degrees.")

    values = np.zeros((field.shape[0], 2, prepared.basis.shape[1]), dtype=field.dtype)
    values[:, : prepared.angular.shape[1], :] = fitted.reshape(
        prepared.basis.shape[1], field.shape[0], prepared.angular.shape[1]
    ).transpose(1, 2, 0)

    return values, singular / np.sqrt(2 if order else 1)


def analysis(
    field: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    areas: np.ndarray,
    limit: int,
    budget: float | None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """
    Solves orthogonal longitude blocks with the same weighted least-squares objective as dense SVD.
    """

    if latitudes.size < limit + 1:

        raise np.linalg.LinAlgError("Quadrature grid cannot resolve the requested harmonic limit.")

    geometry = latitude_geometry(latitudes, longitudes, areas, limit, np.real(field).dtype)
    values = np.zeros((field.shape[0], 2, limit + 1, limit + 1), dtype=field.dtype)
    extrema = []

    for order in range(limit + 1):

        fitted, singular = solve_latitude_order(field, geometry, order)
        values[:, :, order:, order] = fitted
        extrema.extend((singular[0], singular[-1]))

    condition = float(max(extrema) / min(extrema))

    if budget is not None:

        if not np.isfinite(budget) or budget <= 0:

            raise ValueError("Conditioning relative error budget must be finite and positive.")

        if condition * float(np.spacing(np.real(field).dtype.type(1))) > budget:

            raise np.linalg.LinAlgError(
                "Quadrature conditioning exceeds the declared error budget."
            )

    residual = field - synthesis(values, latitudes, longitudes)
    rms = float(np.max(np.sqrt(np.sum(abs(residual) ** 2 * areas, axis=(1, 2)) / areas.sum())))

    return values, {
        "rank": (limit + 1) ** 2,
        "condition": condition,
        "projection_rank": (limit + 1) ** 2,
        "projection_condition": condition,
        "projection_rms_mm": rms,
    }
