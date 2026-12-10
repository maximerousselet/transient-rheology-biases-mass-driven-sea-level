"""
Reads pinned ALNA response JSON without constructing an upstream numerical model.
"""

import hashlib
import json

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .contracts import InputProvenance, ModelSelection, ResponseSource

__all__ = [
    "BOUNDARIES",
    "COMPONENTS",
    "REFERENCE_FRAME",
    "load_response",
    "read_pinned_json",
    "unique_json_object",
    "json_mapping",
    "read_samples",
    "selection_attributes",
    "validate_elastic_flags",
    "validate_sample_block",
]

BOUNDARIES = ["load", "shear", "potential"]
COMPONENTS = ["h", "l", "k"]
REFERENCE_FRAME = "ALNA isomorphic (zero external degree-one potential)"


def read_pinned_json(provenance: InputProvenance) -> object:
    """
    Verifies bytes before parsing, with duplicate JSON keys rejected.
    """

    if not provenance.path.is_absolute():

        raise ValueError("Response input paths must be absolute.")

    content = provenance.path.read_bytes()

    if (
        len(content) != provenance.size_bytes
        or hashlib.sha256(content).hexdigest() != provenance.sha256
    ):

        raise ValueError(f"Response input hash or size mismatch: {provenance.path}.")

    return json.loads(content, object_pairs_hook=unique_json_object)


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """
    Rejects ambiguous JSON maps instead of silently retaining the last value.
    """

    result: dict[str, object] = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(f"Duplicate JSON key: {key}.")

        result[key] = value

    return result


def json_mapping(value: object) -> dict[str, object]:
    """
    Validates an external JSON object with string keys.
    """

    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):

        raise ValueError("Expected a JSON object with string keys.")

    return dict(value)


def read_samples(source: ResponseSource, compact: bool = False) -> xr.DataArray:
    """
    Reads degree-specific real/imaginary arrays with an explicit elastic declaration.
    """

    if not source.association_evidence.strip():

        raise ValueError("Exact model/period association evidence is required.")

    model = json_mapping(read_pinned_json(source.model))
    periods = json_mapping(read_pinned_json(source.period_table))
    validate_elastic_flags(model, source.elastic)

    parts = json_mapping(model.get("love_numbers"))
    real = json_mapping(parts.get("real"))
    imag = json_mapping(parts.get("imag"))

    if set(real) != set(imag) or set(real) != set(periods) or not real:

        raise ValueError(
            "Real, imaginary and period tables must have identical nonempty degree keys."
        )

    blocks: list[np.ndarray] = []
    sample_degrees: list[int] = []
    sample_periods: list[float] = []

    for key in sorted(real, key=int):

        degree = int(key)

        if degree < 1 or str(degree) != key:

            raise ValueError("ALNA degrees must be canonical positive integers.")

        period = np.asarray(periods[key], dtype=np.float64)
        real_values = np.asarray(real[key], dtype=np.float32 if compact else np.float64)
        values = np.asarray(imag[key], dtype=np.float32 if compact else np.float64)

        if real_values.shape != values.shape:

            raise ValueError("Real and imaginary response shapes must agree exactly.")

        values = real_values + 1j * values

        validate_sample_block(period, values, degree, source.elastic)

        blocks.append(values)
        sample_degrees.extend([degree] * period.size)
        sample_periods.extend(period.tolist())

    if not {1, 2}.issubset(sample_degrees):

        raise ValueError("Explicit ALNA degrees one and two are required.")

    return xr.DataArray(
        np.concatenate(blocks),
        dims=("sample", "boundary", "component"),
        coords={
            "degree": ("sample", sample_degrees),
            "period_years": ("sample", sample_periods),
            "boundary": BOUNDARIES,
            "component": COMPONENTS,
        },
        attrs={"units": "1"},
    )


def load_response(selection: ModelSelection, compact: bool = False) -> xr.Dataset:
    """
    Loads pinned pairs, optionally as complex64; no upstream computations or writes occur.
    """

    if selection.reference_frame != REFERENCE_FRAME or not selection.elastic_reference.elastic:

        raise ValueError("Select the ALNA isomorphic frame and a declared elastic reference.")

    response = read_samples(selection.response, compact)
    elastic = read_samples(selection.elastic_reference, compact)
    elastic_degrees = np.unique(elastic.degree.values)
    elastic_values = np.stack(
        [elastic.where(elastic.degree == degree, drop=True).values[0] for degree in elastic_degrees]
    )

    return xr.Dataset(
        {
            "response": response,
            "elastic": xr.DataArray(
                elastic_values,
                dims=("elastic_degree", "boundary", "component"),
                coords={
                    "elastic_degree": elastic_degrees,
                    "boundary": BOUNDARIES,
                    "component": COMPONENTS,
                },
                attrs={"units": "1"},
            ),
        },
        attrs=selection_attributes(selection),
    )


def selection_attributes(selection: ModelSelection) -> dict[str, str | int]:
    """
    Records the selected identities and response conventions at the adapter boundary.
    """

    return {
        "reference_frame": selection.reference_frame,
        "fourier_sign": "exp(+i omega t)",
        "model_sha256": selection.response.model.sha256,
        "period_sha256": selection.response.period_table.sha256,
        "elastic_sha256": selection.elastic_reference.model.sha256,
        "elastic_period_sha256": selection.elastic_reference.period_table.sha256,
        "response_elastic": int(selection.response.elastic),
    }


def validate_elastic_flags(model: dict[str, object], elastic: bool) -> None:
    """
    Checks the declaration against saved ALNA component settings.
    """

    parameters = json_mapping(json_mapping(model.get("solid_earth_parameters")).get("model"))
    flags = json_mapping(parameters.get("component_parameters"))
    viscous = flags.get("viscous_component")
    transient = flags.get("transient_component")

    if not isinstance(viscous, bool) or not isinstance(transient, bool):

        raise ValueError("ALNA viscous/transient component flags must be explicit Booleans.")

    if elastic != (not viscous and not transient):

        raise ValueError("Elastic declaration disagrees with ALNA component flags.")


def validate_sample_block(
    period: NDArray[np.float64],
    values: NDArray[np.complex64] | NDArray[np.complex128],
    degree: int,
    elastic: bool,
) -> None:
    """
    Validates periods, response shape and the ALNA degree-one frame.
    """

    if period.ndim != 1 or period.size < 1 or not np.isfinite(period).all():

        raise ValueError("Periods must be a nonempty finite vector.")

    if np.any(period <= 0) or np.unique(period).size != period.size:

        raise ValueError("Periods must be positive and unique within each degree.")

    if values.shape != (period.size, 3, 3) or not np.isfinite(values).all():

        raise ValueError(f"Invalid ALNA response array at degree {degree}.")

    if degree == 1 and (np.any(values[:, 1:, :] != 0) or np.any(values[:, 0, 2] != 0)):

        raise ValueError("ALNA degree one must use the isomorphic frame and structural zeros.")

    if elastic and (np.any(values.imag != 0) or np.any(values != values[:1])):

        raise ValueError("Declared elastic responses must be real and frequency independent.")
