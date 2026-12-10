"""
Interpolates pinned ALNA responses in log frequency, then degree, without extrapolation.
"""

from collections.abc import Iterator

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .compact import validate_response_batch
from .contracts import LoveNumberResponse, ModelSelection, ResponseBatch
from .packing import batch_slices
from .response_io import (
    BOUNDARIES,
    COMPONENTS,
    REFERENCE_FRAME,
    load_response,
    selection_attributes,
    validate_sample_block,
)

__all__ = [
    "response_batches",
    "SECONDS_PER_YEAR",
    "load_response",
    "interpolate_response",
    "reestimation_ratio",
    "bracket_indices",
    "validate_request",
    "degree_neighbours",
    "interpolate_frequency",
    "interpolate_degree",
    "validate_source",
    "validate_degree_coordinates",
]

SECONDS_PER_YEAR = 31557600.0


def bracket_indices(
    samples: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.int64]:
    """
    Returns lower indices including exact upper endpoints, rejecting extrapolation.
    """

    if samples.size < 2 or np.any(targets < samples[0]) or np.any(targets > samples[-1]):

        raise ValueError("Requested coordinates lack per-degree bracketing coverage.")

    return np.clip(np.searchsorted(samples, targets, side="right") - 1, 0, samples.size - 2)


def validate_request(axis: xr.DataArray, dimension: str) -> NDArray[np.float64]:
    """
    Requires a nonempty positive, finite and increasing coordinate vector.
    """

    values = np.asarray(axis.values, dtype=np.float64)

    if axis.dims != (dimension,) or values.size == 0 or not np.isfinite(values).all():

        raise ValueError("Requested coordinates must be a nonempty finite vector.")

    if np.any(values <= 0) or np.any(np.diff(values) <= 0):

        raise ValueError("Requested coordinates must be positive, unique and increasing.")

    if dimension == "degree" and np.any(values != np.floor(values)):

        raise ValueError("Requested degrees must be positive integers.")

    if dimension == "frequency" and axis.attrs.get("units") != "Hz":

        raise ValueError("Requested frequencies must declare Hz.")

    return values


def degree_neighbours(samples: NDArray[np.float64], degree: float) -> tuple[float, float, float]:
    """
    Finds exact or bracketing degrees and the linear interpolation fraction.
    """

    if degree in samples:

        return degree, degree, 0.0

    position = bracket_indices(samples, np.array([degree]))[0]
    lower, upper = samples[position : position + 2]

    return float(lower), float(upper), float((degree - lower) / (upper - lower))


def interpolate_frequency(
    block: xr.DataArray,
    frequencies: NDArray[np.float64],
    elastic: bool,
    compact: bool = False,
) -> xr.Dataset:
    """
    Interpolates complex components separately through real log-frequency weights.
    """

    sampled_hz = 1.0 / (block.period_years.values * SECONDS_PER_YEAR)
    order = np.argsort(sampled_hz)
    sampled_hz = sampled_hz[order]
    block_values = block.values[order].astype(np.complex64 if compact else np.complex128)

    if elastic:

        values = np.broadcast_to(block_values[0], (frequencies.size, 3, 3))
        bounds = np.full((frequencies.size, 2), sampled_hz[0])
        fraction = np.zeros(frequencies.size)

    else:

        positions = bracket_indices(sampled_hz, frequencies)
        left, right = sampled_hz[positions], sampled_hz[positions + 1]
        fraction = np.log(frequencies / left) / np.log(right / left)
        weights = fraction.astype(np.float32 if compact else np.float64)[:, None, None]
        values = block_values[positions] * (1 - weights) + block_values[positions + 1] * weights
        bounds = np.stack([left, right], axis=1)

    return xr.Dataset(
        {
            "values": (("frequency", "boundary", "component"), values),
            "sample_frequency_hz": (("frequency", "bound"), bounds),
            "log_frequency_fraction": ("frequency", fraction),
        },
        coords={
            "frequency": frequencies,
            "boundary": BOUNDARIES,
            "component": COMPONENTS,
            "bound": ["lower", "upper"],
        },
    )


def interpolate_degree(
    source: xr.Dataset,
    degree: float,
    frequencies: NDArray[np.float64],
    elastic: bool,
    compact: bool = False,
) -> xr.Dataset:
    """
    Combines independent frequency interpolation at both bounding sampled degrees.
    """

    lower, upper, weight = degree_neighbours(
        np.unique(source.degree.values).astype(np.float64), degree
    )
    sides = [
        interpolate_frequency(
            source.response.where(source.degree == neighbour, drop=True),
            frequencies,
            elastic,
            compact,
        )
        for neighbour in (lower, upper)
    ]
    combined = xr.concat(sides, xr.IndexVariable("neighbour", ["lower", "upper"]))
    result = combined.drop_vars("values")
    result["values"] = sides[0]["values"] * (1 - weight) + sides[1]["values"] * weight
    result["sample_degree"] = xr.DataArray([lower, upper], dims="neighbour")
    result["degree_fraction"] = xr.DataArray(weight)
    lower, upper, weight = degree_neighbours(
        source.elastic_degree.values.astype(np.float64), degree
    )
    dtype = np.complex64 if compact else np.complex128
    result["elastic"] = (
        source.elastic.sel(elastic_degree=lower, drop=True).astype(dtype) * (1 - weight)
        + source.elastic.sel(elastic_degree=upper, drop=True).astype(dtype) * weight
    )

    return result.expand_dims(degree=[int(degree)])


def interpolate_response(
    source: xr.Dataset,
    selection: ModelSelection,
    positive_frequencies_hz: xr.DataArray,
    degrees: xr.DataArray,
) -> LoveNumberResponse:
    """
    Returns owned complex128 positive-Hz responses and per-neighbour coverage diagnostics.
    """

    validate_source(source, selection)
    frequencies = validate_request(positive_frequencies_hz, "frequency")
    requested_degrees = validate_request(degrees, "degree")
    combined = xr.concat(
        [
            interpolate_degree(source, degree, frequencies, selection.response.elastic)
            for degree in requested_degrees
        ],
        dim="degree",
        data_vars="minimal",
        coords="minimal",
        compat="equals",
    )
    values = combined["values"].transpose("frequency", "degree", "boundary", "component")
    values.attrs = {"units": "1"}
    values.frequency.attrs["units"] = "Hz"
    elastic = combined.elastic.transpose("degree", "boundary", "component")
    elastic.attrs = {"units": "1"}
    coverage = combined.drop_vars(["values", "elastic", "boundary", "component"]).transpose(
        "frequency", "degree", "neighbour", "bound", missing_dims="ignore"
    )
    coverage.attrs = {
        "direct_sample_comparison": "not performed",
        "elastic_broadcast": selection.response.elastic,
    }

    return LoveNumberResponse(values, elastic, selection, coverage)


def validate_source(source: xr.Dataset, selection: ModelSelection) -> None:
    """
    Rejects altered schema, nonfinite samples and mismatched selection identities.
    """

    if (
        selection.reference_frame != REFERENCE_FRAME
        or not selection.elastic_reference.elastic
        or any(
            source.attrs.get(key) != value for key, value in selection_attributes(selection).items()
        )
    ):

        raise ValueError("Response source does not match the selected identities and conventions.")

    for name, dimensions in (
        ("response", ("sample", "boundary", "component")),
        ("elastic", ("elastic_degree", "boundary", "component")),
    ):

        if name not in source or source[name].dims != dimensions:

            raise ValueError("Response source has invalid dimensions.")

        if (
            source[name].dtype not in (np.dtype("complex64"), np.dtype("complex128"))
            or not np.isfinite(source[name]).all()
        ):

            raise ValueError("Response values must be finite complex64 or complex128.")

    if any(
        name not in source.coords
        for name in (
            "degree",
            "period_years",
            "elastic_degree",
            "boundary",
            "component",
        )
    ):

        raise ValueError("Response source is missing required labelled coordinates.")

    if list(source.boundary.values) != BOUNDARIES or list(source.component.values) != COMPONENTS:

        raise ValueError("Response boundary/component indexing is invalid.")

    validate_degree_coordinates(source)

    for degree in np.unique(source.degree):

        block = source.response.where(source.degree == degree, drop=True)
        validate_sample_block(
            block.period_years.values,
            block.values,
            int(degree),
            selection.response.elastic,
        )

    for degree in source.elastic_degree.values:

        validate_sample_block(
            np.array([1.0]),
            source.elastic.sel(elastic_degree=degree).values[None, :, :],
            int(degree),
            True,
        )


def validate_degree_coordinates(source: xr.Dataset) -> None:
    """
    Checks degree coverage and sample/period alignment before numerical interpolation.
    """

    if source.degree.dims != ("sample",) or source.period_years.dims != ("sample",):

        raise ValueError("Response degree/period coordinates must label samples.")

    for coordinate in (source.degree, source.elastic_degree):

        if (
            not np.isfinite(coordinate).all()
            or np.any(coordinate.values < 1)
            or np.any(coordinate.values != np.floor(coordinate.values))
            or not {1, 2}.issubset(coordinate.values)
        ):

            raise ValueError(
                "Response coordinates require positive integer degrees including one and two."
            )

    if np.unique(source.elastic_degree).size != source.sizes["elastic_degree"] or np.any(
        np.diff(source.elastic_degree.values) <= 0
    ):

        raise ValueError("Elastic reference requires unique increasing degrees.")


def reestimation_ratio(response: LoveNumberResponse | ResponseBatch) -> xr.DataArray:
    """
    Returns (1+k_elastic)/(1+k_selected), excluding spatial degree zero and DC.
    """

    potential = response.values.sel(boundary="load", component="k", drop=True)
    elastic = response.elastic_values.sel(boundary="load", component="k", drop=True)

    if (
        potential.dims != ("frequency", "degree")
        or elastic.dims != ("degree",)
        or not np.array_equal(potential.degree, elastic.degree)
    ):

        raise ValueError("Re-estimation requires matching positive degree/frequency response axes.")

    if (
        np.any(potential.degree.values < 1)
        or np.any(potential.frequency.values <= 0)
        or (isinstance(response, LoveNumberResponse) and response.fourier_sign != "exp(+i omega t)")
    ):

        raise ValueError("Re-estimation excludes DC, degree zero and unknown Fourier signs.")

    denominator = 1 + potential
    numerator = 1 + elastic
    guard = (
        64
        * np.spacing(np.float32(1) if potential.dtype == np.complex64 else np.float64(1))
        * np.maximum(1, np.abs(potential))
    )

    if (
        not np.isfinite(denominator).all()
        or not np.isfinite(numerator).all()
        or np.any(np.abs(denominator) <= guard)
    ):

        raise ValueError("Invalid or numerically singular load-potential denominator.")

    ratio = (numerator / denominator).transpose("frequency", "degree").astype(potential.dtype)
    ratio.attrs = {
        "units": "1",
        "fourier_sign": "exp(+i omega t)",
        "degree_zero": "bypass",
    }

    return ratio


def response_batches(
    source: xr.Dataset,
    selection: ModelSelection,
    positive_frequencies_hz: xr.DataArray,
    degrees: xr.DataArray,
    frequency_width: int,
) -> Iterator[ResponseBatch]:
    """
    Yields disposable complex64 responses with bounded ragged-neighbour coverage diagnostics.
    """

    validate_source(source, selection)
    frequencies = validate_request(positive_frequencies_hz, "frequency")
    requested_degrees = validate_request(degrees, "degree")

    for section in batch_slices(frequencies.size, frequency_width):

        combined = xr.concat(
            [
                interpolate_degree(
                    source,
                    degree,
                    frequencies[section],
                    selection.response.elastic,
                    compact=True,
                )
                for degree in requested_degrees
            ],
            dim="degree",
            data_vars="minimal",
            coords="minimal",
            compat="equals",
        )
        values = combined["values"].transpose("frequency", "degree", "boundary", "component")
        values.attrs = {"units": "1"}
        values.frequency.attrs["units"] = "Hz"
        elastic = combined.elastic.transpose("degree", "boundary", "component")
        elastic.attrs = {"units": "1"}
        coverage = combined.drop_vars(["values", "elastic", "boundary", "component"]).transpose(
            "frequency", "degree", "neighbour", "bound", missing_dims="ignore"
        )
        coverage.attrs = {
            "direct_sample_comparison": "not performed",
            "elastic_broadcast": selection.response.elastic,
        }
        result = ResponseBatch(values, elastic, coverage, selection)
        validate_response_batch(result, frequencies[section])
        yield result
        del result, values, elastic, coverage, combined
