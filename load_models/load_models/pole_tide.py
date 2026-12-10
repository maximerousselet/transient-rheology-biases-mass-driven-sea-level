"""
Replaces an explicitly removed solid-Earth pole tide in the Stokes domain.
"""

from dataclasses import replace

import numpy as np
import xarray as xr

from .compact import validate_response_batch, validate_spectral_batch
from .contracts import (
    FourierGeometry,
    LoadHistory,
    LoveNumberResponse,
    ResponseBatch,
    RunSpec,
    SpectralBatch,
    StageDiagnostics,
    StageResult,
    validate_harmonics,
)
from .harmonics import ewh_stokes_factor
from .packing import mode_indices
from .response_io import REFERENCE_FRAME
from .spectral import forward_block

__all__ = [
    "prepare_pole_spectrum",
    "replace_pole_batch",
    "validate_batch_response",
    "validate_pole_inputs",
    "validate_pole_spectrum",
    "convert_reference_batch",
    "reconstruction_reference_factor",
    "replace_pole_tide",
    "validate_pole",
    "spectral_response",
    "forward_history",
    "real_spectrum",
]


def real_spectrum(values: np.ndarray) -> np.ndarray:
    """
    Transforms real odd histories with exactly conjugate negative-frequency partners.
    """

    positive = np.fft.rfft(values, axis=0)
    return np.concatenate((positive, positive[:0:-1].conj()), axis=0)


def forward_history(history: LoadHistory) -> xr.DataArray:
    """
    Takes an odd-length FFT on the recorded uniform physical seconds axis.
    """

    coefficients = history.coefficients
    validate_harmonics(coefficients, "time")
    seconds = np.asarray(history.time_axis.coordinates.time.values, dtype=float)

    if (
        seconds.size < 3
        or seconds.size % 2 != 1
        or seconds[-1] <= seconds[0]
        or not (np.array_equal(coefficients.time.values, seconds) and np.isfinite(seconds).all())
        or not np.allclose(np.diff(seconds), seconds[1] - seconds[0], rtol=1e-10, atol=0)
    ):

        raise ValueError("Pole replacement requires matching odd uniform physical-time axes.")

    result = coefficients.rename(time="frequency").copy(
        data=real_spectrum(coefficients.values).astype(np.complex128)
    )
    result = result.assign_coords(frequency=np.fft.fftfreq(seconds.size, seconds[1] - seconds[0]))
    result.frequency.attrs["units"] = "Hz"
    return result


def spectral_response(positive: xr.DataArray, coefficients: xr.DataArray) -> xr.DataArray:
    """
    Expands positive-frequency degree responses by conjugacy, with zero DC.
    """

    frequencies = coefficients.frequency.values
    degrees = coefficients.degree.values[1:]

    if (
        positive.dims != ("frequency", "degree")
        or not np.array_equal(positive.degree.values, degrees)
        or not np.array_equal(positive.frequency.values, frequencies[frequencies > 0])
        or not np.isfinite(positive.values).all()
    ):

        raise ValueError("Response must exactly cover all positive FFT frequencies and degrees.")

    values = np.zeros((frequencies.size, degrees.size), dtype=np.complex128)
    values[frequencies > 0] = positive.values
    values[frequencies < 0] = positive.values[::-1].conjugate()
    return xr.DataArray(
        values,
        dims=("frequency", "degree"),
        coords={"frequency": frequencies, "degree": degrees},
    )


def validate_pole(pole: xr.Dataset, history: LoadHistory, spec: RunSpec) -> float:
    """
    Requires signed anomalies and the actual correction removed upstream, without guessing it.
    """

    return validate_pole_inputs(pole, history.coefficients.time.values, spec)


def validate_pole_inputs(pole: xr.Dataset, seconds: np.ndarray, spec: RunSpec) -> float:
    """
    Validates signed pole inputs against the complete shared physical-time geometry.
    """

    for declaration in (
        spec.inputs.pole_correction_provenance,
        spec.inputs.ocean_pole_correction_provenance,
    ):

        if not declaration.strip() or "unknown" in declaration.lower():

            raise ValueError("Known solid-Earth and ocean pole correction provenance is required.")

    if (
        pole.attrs.get("correction_provenance") != spec.inputs.pole_correction_provenance
        or pole.attrs.get("correction_action") != "removed_from_input"
        or pole.attrs.get("signs") != "m1=x-xs; m2=-(y-ys)"
        or "time" not in pole.coords
        or not np.array_equal(pole.time.values, seconds)
    ):

        raise ValueError(
            "Pole correction provenance, removal sign or time mapping is incompatible."
        )

    for name, units in (
        ("m1", "rad"),
        ("m2", "rad"),
        ("conventional_c21", "1"),
        ("conventional_s21", "1"),
    ):

        if (
            name not in pole
            or pole[name].dims != ("time",)
            or pole[name].attrs.get("units") != units
            or not np.isfinite(pole[name].values).all()
            or np.iscomplexobj(pole[name].values)
        ):

            raise ValueError(
                "Pole inputs require finite real signed radians and dimensionless Stokes."
            )

    scale = pole.attrs.get("centrifugal_stokes_per_radian")

    if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:

        raise ValueError("Declare the positive centrifugal Stokes scale Omega^2 R^3/(sqrt(15) GM).")

    return float(scale)


def replace_pole_tide(
    history: LoadHistory, pole: xr.Dataset, response: LoveNumberResponse, spec: RunSpec
) -> StageResult:
    """
    Adds back the removed conventional tide and subtracts the selected tide before re-estimation.
    """

    coefficients = forward_history(history)
    scale = validate_pole(pole, history, spec)

    if (
        coefficients.sizes["degree"] < 3
        or history.convention != spec.convention
        or response.selection != spec.inputs.response
        or response.fourier_sign != "exp(+i omega t)"
        or any(
            reference.reference_frame != spec.convention.reference_frame
            for reference in (
                spec.inputs.selected_ewh_reference,
                response.selection,
            )
        )
    ):

        raise ValueError(
            "Pole replacement requires degree two and compatible response/conventions."
        )

    selected = coefficients * reconstruction_reference_factor(spec, coefficients.degree)
    selected.attrs = coefficients.attrs.copy()
    potential = spectral_response(
        response.values.sel(boundary="potential", component="k", drop=True),
        coefficients,
    ).sel(degree=2)
    conventional = real_spectrum(
        np.stack([pole.conventional_c21.values, pole.conventional_s21.values], axis=1)
    )
    modelled = (
        -scale
        * potential.values[:, None]
        * real_spectrum(np.stack([pole.m1.values, pole.m2.values], axis=1))
    )
    conventional[0] = 0
    correction = conventional - modelled
    factor = float(
        ewh_stokes_factor(spec.inputs.selected_ewh_reference, coefficients.degree).sel(degree=2)
    )
    selected.values[:, :, 2, 1] += factor * correction

    if spec.convention.mass_convention == "zero":

        selected.values[:, :, 0, 0] = 0

    auxiliary = xr.Dataset(
        {
            "conventional_pole_stokes": (("frequency", "cs"), conventional),
            "selected_pole_stokes": (("frequency", "cs"), modelled),
            "replacement_stokes": (("frequency", "cs"), correction),
        },
        coords={"frequency": coefficients.frequency, "cs": coefficients.cs},
    )
    auxiliary.attrs = {"units": "1", "replacement": "conventional minus selected"}
    diagnostics = StageDiagnostics(
        xr.Dataset(
            attrs={
                "domain": "frequency",
                "load_ratio_applications": 0,
                "input_degree_one_policy": "retain_until_replacement",
                "correction_provenance": spec.inputs.pole_correction_provenance,
                "ocean_pole_correction": "retained upstream",
                "centrifugal_stokes_per_radian": scale,
            }
        ),
        xr.Dataset(),
        auxiliary,
    )
    validate_harmonics(selected, "frequency")
    return StageResult(
        "pole_tide",
        selected,
        diagnostics,
        spec.convention,
        spec.inputs.selected_ewh_reference,
        history.provenance,
    )


def prepare_pole_spectrum(pole: xr.Dataset, geometry: FourierGeometry, spec: RunSpec) -> xr.Dataset:
    """
    Transforms four complete pole signals to positive complex64 spectra, with explicit zero DC.
    """

    scale = validate_pole_inputs(pole, geometry.seconds, spec)
    result = xr.Dataset(coords={"frequency": geometry.frequencies, "cs": ["C", "S"]})

    for name, columns in (
        ("anomaly", ("m1", "m2")),
        ("conventional", ("conventional_c21", "conventional_s21")),
    ):

        signals = np.stack(
            [np.asarray(pole[column].values, dtype=np.float32) for column in columns],
            axis=1,
        )
        spectrum = forward_block(signals, geometry, max_modes=2)
        spectrum[0] = 0
        result[name] = (("frequency", "cs"), spectrum)
        del signals, spectrum

    result.attrs = dict(pole.attrs)
    result.attrs["centrifugal_stokes_per_radian"] = scale
    return result


def validate_batch_response(
    batch: SpectralBatch,
    response: ResponseBatch | None,
    geometry: FourierGeometry,
    spec: RunSpec,
) -> None:
    """
    Requires exact positive bins and selected degree coverage, never a fabricated DC response.
    """

    limit = spec.settings.spatial.harmonic_limit
    validate_spectral_batch(batch, geometry, (limit + 1) ** 2)
    frequencies = geometry.frequencies[max(1, batch.frequency_start) : batch.frequency_stop]

    if frequencies.size == 0:

        if response is not None:

            raise ValueError("A DC-only block must not supply Love numbers.")

        return

    if response is None or response.selection != spec.inputs.response:

        raise ValueError("Positive bins require the pinned selected response.")

    validate_response_batch(response, frequencies)

    if (
        not np.array_equal(response.values.degree.values, np.arange(1, limit + 1))
        or response.selection.reference_frame != spec.convention.reference_frame
    ):

        raise ValueError("Response must cover the selected degrees and reference frame.")


def replace_pole_batch(
    batch: SpectralBatch,
    pole: xr.Dataset,
    response: ResponseBatch | None,
    geometry: FourierGeometry,
    spec: RunSpec,
) -> SpectralBatch:
    """
    Returns an owned packed block in selected-elastic EWH after conventional-minus-selected tide.
    """

    validate_batch_response(batch, response, geometry, spec)
    scale = validate_pole_spectrum(pole, batch, geometry, spec)

    if spec.settings.spatial.harmonic_limit < 2:

        raise ValueError("Pole replacement requires degree two.")

    section = slice(batch.frequency_start, batch.frequency_stop)
    modes = mode_indices(spec.settings.spatial.harmonic_limit)[batch.mode_start : batch.mode_stop]
    values = convert_reference_batch(batch, modes, spec)
    factor = float(
        ewh_stokes_factor(
            spec.inputs.selected_ewh_reference, xr.DataArray([2], dims="degree")
        ).values[0]
    )
    offset = int(batch.frequency_start == 0)

    if response is not None:

        potential = response.values.sel(degree=2, boundary="potential", component="k").values

        for column, mode in enumerate(modes):

            if tuple(mode[1:]) == (2, 1):

                correction = pole.conventional.values[section, mode[0]][offset:] + (
                    np.float32(scale) * potential * pole.anomaly.values[section, mode[0]][offset:]
                )
                values[offset:, column] += np.float32(factor) * correction

    if spec.convention.mass_convention == "zero":

        values[:, modes[:, 1] == 0] = 0

    return replace(batch, values=values)


def validate_pole_spectrum(
    pole: xr.Dataset, batch: SpectralBatch, geometry: FourierGeometry, spec: RunSpec
) -> float:
    """
    Checks borrowed pole spectra and returns the declared centrifugal scale.
    """

    if spec.inputs.selected_ewh_reference.reference_frame != spec.convention.reference_frame:

        raise ValueError("Pole conversion requires compatible EWH reference frames.")

    if (
        pole.attrs.get("correction_provenance") != spec.inputs.pole_correction_provenance
        or pole.attrs.get("correction_action") != "removed_from_input"
        or pole.attrs.get("signs") != "m1=x-xs; m2=-(y-ys)"
        or not np.array_equal(pole.frequency.values, geometry.frequencies)
        or not np.array_equal(pole.cs.values, ["C", "S"])
    ):

        raise ValueError("Pole spectra require compatible geometry, conventions and provenance.")

    section = slice(batch.frequency_start, batch.frequency_stop)

    for name in ("anomaly", "conventional"):

        if (
            pole[name].dims != ("frequency", "cs")
            or pole[name].dtype != np.complex64
            or not np.isfinite(pole[name].values[section]).all()
            or np.any(pole[name].values[0] != 0)
        ):

            raise ValueError("Pole spectra require finite positive complex64 signals and zero DC.")

    scale = pole.attrs.get("centrifugal_stokes_per_radian")

    if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:

        raise ValueError("Pole spectra require a finite positive centrifugal scale.")

    return float(scale)


def convert_reference_batch(batch: SpectralBatch, modes: np.ndarray, spec: RunSpec) -> np.ndarray:
    """
    Converts a borrowed packed EWH block into owned selected-elastic EWH storage.
    """

    degrees = xr.DataArray(np.arange(spec.settings.spatial.harmonic_limit + 1), dims="degree")
    factor = reconstruction_reference_factor(spec, degrees).values
    return batch.values * factor[modes[:, 1]].astype(np.float32)[None, :]


def reconstruction_reference_factor(spec: RunSpec, degrees: xr.DataArray) -> xr.DataArray:
    """
    Converts degrees two and higher, retaining input degree one until its replacement stage.
    """

    source = spec.inputs.input_ewh_reference
    target = spec.inputs.selected_ewh_reference
    different_frame = source.reference_frame != target.reference_frame

    if target.reference_frame != spec.convention.reference_frame or (
        different_frame
        and (source.reference_frame != "CF" or target.reference_frame != REFERENCE_FRAME)
    ):

        raise ValueError("Reconstruction requires compatible selected and declared input frames.")

    factor = ewh_stokes_factor(target, degrees) / ewh_stokes_factor(source, degrees)
    factor.loc[{"degree": 0}] = 1

    factor.loc[{"degree": 1}] = 1

    return factor
