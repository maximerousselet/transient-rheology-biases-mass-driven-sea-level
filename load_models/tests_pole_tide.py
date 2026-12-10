"""
Proves Stokes replacement signs, single conversion and temporal phase on synthetic signals.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.contracts import (
    EwhReference,
    FourierGeometry,
    HarmonicConvention,
    HistoryConstraints,
    HistoryPolicy,
    InputProvenance,
    LoadHistory,
    LoveNumberResponse,
    ModelSelection,
    ReconstructionSettings,
    ResponseBatch,
    ResponseSource,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    SpectralBatch,
    TimeAxis,
    TimePolicy,
)
from load_models.harmonics import ewh_stokes_factor
from load_models.leakage import to_time_domain
from load_models.packing import batch_slices, mode_indices, pack_block
from load_models.pole_tide import (
    prepare_pole_spectrum,
    real_spectrum,
    replace_pole_batch,
    replace_pole_tide,
)
from load_models.reestimation import reestimate_batch, reestimate_load
from load_models.response_io import REFERENCE_FRAME
from load_models.spectral import forward_block, inverse_block


def synthetic_case() -> tuple[LoadHistory, xr.Dataset, LoveNumberResponse, RunSpec]:
    """
    Constructs independent cosine/sine poles and distinct input/selected elastic references.
    """

    source = InputProvenance(Path("synthetic"), "0" * 64, 0, "synthetic", "analytic", ())
    elastic_source = ResponseSource(source, source, "analytic", True)
    selection = ModelSelection(elastic_source, elastic_source, "synthetic")
    reference = EwhReference(
        xr.DataArray([-0.1, -0.2], dims="degree", coords={"degree": [1, 2]}),
        6.4e6,
        5500,
        1000,
        source,
        "synthetic",
    )
    spec = RunSpec(
        "synthetic",
        "trend",
        RunInputs(
            (source,),
            selection,
            replace(reference, load_potential=reference.load_potential * 0.5),
            reference,
            "analytic correction removed",
            "analytic ocean retained",
        ),
        HarmonicConvention("synthetic"),
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0), TimePolicy(2), SpatialPolicy(2, (0,), (0,), 1e-10)
        ),
    )
    seconds = np.arange(9, dtype=float) * 2
    frequencies = np.fft.fftfreq(9, 2)
    angle = 2 * np.pi * np.arange(9) / 9
    coefficients = xr.DataArray(
        np.zeros((9, 2, 3, 3)),
        dims=("time", "cs", "degree", "order"),
        coords={"time": seconds, "cs": ["C", "S"], "degree": [0, 1, 2], "order": [0, 1, 2]},
        attrs={"units": "mm"},
    )
    coefficients.values[:, 0, 0, 0] = 7
    coefficients.values[:, 0, 2, 0] = np.cos(angle)
    constraints = HistoryConstraints(
        xr.DataArray(), xr.DataArray(), xr.DataArray(), xr.DataArray(), 1
    )
    axis = TimeAxis(xr.Dataset(coords={"time": seconds, "frequency": frequencies}), "synthetic")
    history = LoadHistory(coefficients, constraints, axis, spec.convention, 1, (source,))
    values = xr.DataArray(
        np.zeros((4, 2, 3, 3), dtype=np.complex128),
        dims=("frequency", "degree", "boundary", "component"),
        coords={
            "frequency": frequencies[frequencies > 0],
            "degree": [1, 2],
            "boundary": ["load", "shear", "potential"],
            "component": ["h", "l", "k"],
        },
    )
    values.loc[{"boundary": "load", "component": "k"}] = [-0.1, -0.2]
    values.loc[{"boundary": "potential", "component": "k"}] = 0.3
    response = LoveNumberResponse(
        values, values.isel(frequency=0, drop=True).copy(), selection, xr.Dataset()
    )
    pole = xr.Dataset(
        {
            "m1": ("time", np.cos(angle) * 1e-6, {"units": "rad"}),
            "m2": ("time", np.sin(angle) * 2e-6, {"units": "rad"}),
            "conventional_c21": ("time", -3e-10 * np.cos(angle), {"units": "1"}),
            "conventional_s21": ("time", -6e-10 * np.sin(angle), {"units": "1"}),
        },
        coords={"time": seconds},
        attrs={
            "signs": "m1=x-xs; m2=-(y-ys)",
            "correction_action": "removed_from_input",
            "correction_provenance": spec.inputs.pole_correction_provenance,
            "centrifugal_stokes_per_radian": 1e-3,
        },
    )
    return history, pole, response, spec


def test_identical_response_identity() -> None:
    """
    Identical solid tides cancel; load conversion reconciles the independent input reference.
    """

    history, pole, response, spec = synthetic_case()
    original = history.coefficients.copy(deep=True)
    stage = replace_pole_tide(history, pole, response, spec)
    result = reestimate_load(stage, response, spec)
    recovered = to_time_domain(result, history.time_axis)
    ratio = ewh_stokes_factor(
        spec.inputs.selected_ewh_reference, original.degree
    ) / ewh_stokes_factor(spec.inputs.input_ewh_reference, original.degree)
    expected = original * ratio
    np.testing.assert_allclose(recovered.coefficients, expected, atol=2e-14)
    xr.testing.assert_identical(history.coefficients, original)
    np.testing.assert_allclose(stage.diagnostics.auxiliary.replacement_stokes, 0, atol=1e-24)


def test_single_conversion_and_phase() -> None:
    """
    Recovers known raw gravity minus selected tide with one anelastic EWH conversion.
    """

    history, pole, response, spec = synthetic_case()
    response.values.loc[{"boundary": "potential", "component": "k"}] = 0.4 - 0.1j
    response.values.loc[{"boundary": "load", "component": "k"}] = -0.3 + 0.2j
    before = history.coefficients.copy(deep=True)
    stage = replace_pole_tide(history, pole, response, spec)
    result = reestimate_load(stage, response, spec)
    recovered = to_time_domain(result, history.time_axis)
    angle = 2 * np.pi * np.arange(9) / 9
    scale = float(
        ewh_stokes_factor(spec.inputs.selected_ewh_reference, before.degree).sel(degree=2)
    )
    # Independent phasors: m1=cos, m2=2 sin; conventional tide is -0.3*scale*m.
    transfer = (0.1 - 0.1j) * 1e-3 * 0.8 / (0.7 + 0.2j)
    expected_c = scale * 1e-6 * (transfer.real * np.cos(angle) - transfer.imag * np.sin(angle))
    expected_s = scale * 2e-6 * (transfer.real * np.sin(angle) + transfer.imag * np.cos(angle))
    np.testing.assert_allclose(
        recovered.coefficients.sel(cs="C", degree=2, order=1), expected_c, atol=2e-14
    )
    np.testing.assert_allclose(
        recovered.coefficients.sel(cs="S", degree=2, order=1), expected_s, atol=2e-14
    )
    np.testing.assert_allclose(recovered.coefficients.sel(cs="C", degree=0, order=0), 7)
    xr.testing.assert_identical(history.coefficients, before)


@pytest.mark.parametrize("failure", ["provenance", "units", "sign", "scale", "frequency", "time"])
def test_pole_preflight(failure: str) -> None:
    """
    Rejects scientifically ambiguous input before applying a correction.
    """

    history, pole, response, spec = synthetic_case()

    if failure == "provenance":

        spec = replace(spec, inputs=replace(spec.inputs, pole_correction_provenance="unknown"))

    elif failure == "units":

        pole.m1.attrs["units"] = "arcsec"

    elif failure == "sign":

        pole.attrs["correction_action"] = "added_to_input"

    elif failure == "scale":

        pole.attrs["centrifugal_stokes_per_radian"] = -1

    elif failure == "frequency":

        response = replace(response, values=response.values.assign_coords(frequency=np.arange(4)))

    else:

        pole = pole.assign_coords(time=np.arange(9))

    with pytest.raises(ValueError):

        replace_pole_tide(history, pole, response, spec)


def test_reestimation_order_and_mass() -> None:
    """
    Rejects repeated ratios and singular response, preserving the configured spatial mass rule.
    """

    history, pole, response, spec = synthetic_case()
    convention = replace(spec.convention, mass_convention="zero")
    spec = replace(spec, convention=convention)
    history = replace(history, convention=convention)
    stage = replace_pole_tide(history, pole, response, spec)
    result = reestimate_load(stage, response, spec)
    assert np.all(result.coefficients.sel(degree=0).values == 0)

    with pytest.raises(ValueError):

        reestimate_load(result, response, spec)

    response.values.loc[{"boundary": "load", "component": "k"}] = -1

    with pytest.raises(ValueError, match="singular"):

        reestimate_load(stage, response, spec)


def test_frequency_dependent_response() -> None:
    """
    Applies different amplitude/phase at two independent bins without spatial C/S mixing.
    """

    history, pole, response, spec = synthetic_case()
    angle = 2 * np.pi * np.arange(9) / 9
    pole["m1"].values[:] = 1e-6 * (np.cos(angle) + np.cos(2 * angle))
    pole["conventional_c21"].values[:] = -3e-4 * pole.m1.values
    original = pole.copy(deep=True)
    response.values.loc[{"boundary": "potential", "component": "k"}] = 0.3
    response.values.values[0, :, 2, 2] = 0.5 - 0.1j
    response.values.values[1, :, 2, 2] = 0.1 + 0.2j
    result = reestimate_load(replace_pole_tide(history, pole, response, spec), response, spec)
    recovered = to_time_domain(result, history.time_axis)
    scale = float(
        ewh_stokes_factor(spec.inputs.selected_ewh_reference, history.coefficients.degree).sel(
            degree=2
        )
    )
    expected = (
        scale
        * 1e-9
        * (
            0.2 * np.cos(angle)
            + 0.1 * np.sin(angle)
            - 0.2 * np.cos(2 * angle)
            - 0.2 * np.sin(2 * angle)
        )
    )
    np.testing.assert_allclose(
        recovered.coefficients.sel(cs="C", degree=2, order=1), expected, atol=2e-14
    )
    xr.testing.assert_identical(pole, original)


@pytest.mark.parametrize("frequency_width,mode_width", [(1, 1), (2, 4), (5, 9)])
@pytest.mark.parametrize("mass", ["preserve", "zero"])
def test_compact_pole_reestimation(frequency_width: int, mode_width: int, mass: str) -> None:
    """
    Matches analytic complex v1 replacement on packed partitions without changing source inputs.
    """

    history, pole, response, spec = synthetic_case()
    response.values.loc[{"boundary": "potential", "component": "k"}] = 0.4 - 0.1j
    response.values.loc[{"boundary": "load", "component": "k"}] = -0.3 + 0.2j
    spec = replace(
        spec,
        convention=replace(
            spec.convention, mass_convention="zero" if mass == "zero" else "preserve"
        ),
    )
    history = replace(history, convention=spec.convention)
    geometry = FourierGeometry(9, 2, 0, "2003-01-01", 4, 2, (0, 6))
    pole_spectrum = prepare_pole_spectrum(pole, geometry, spec)
    assert pole_spectrum.anomaly.dtype == np.complex64
    assert pole_spectrum.sizes["frequency"] == 5
    expected = to_time_domain(
        reestimate_load(replace_pole_tide(history, pole, response, spec), response, spec),
        history.time_axis,
    )
    packed = pack_block(history.coefficients.values.astype(np.float32), 9)
    spectrum = forward_block(packed, geometry, 9)
    result = compact_spectrum_result(
        spectrum, pole_spectrum, response, geometry, spec, (frequency_width, mode_width)
    )

    actual = inverse_block(result, geometry, 9)
    reference = pack_block(expected.coefficients.values.astype(np.float32), 9)
    np.testing.assert_allclose(actual, reference, atol=3e-6, rtol=3e-6)
    np.testing.assert_array_equal(spectrum, forward_block(packed, geometry, 9))
    xr.testing.assert_identical(pole, synthetic_case()[1])


@pytest.mark.parametrize(
    "failure", ["dc_response", "frequency", "degree", "scale", "pole_dc", "reference"]
)
def test_compact_pole_guards(failure: str) -> None:
    """
    Rejects ambiguous bins, malformed pole spectra and incompatible elastic references.
    """

    history, pole, response, spec = synthetic_case()
    geometry = FourierGeometry(9, 2, 0, "2003-01-01", 4, 2, (0, 6))
    prepared = prepare_pole_spectrum(pole, geometry, spec)
    values = forward_block(
        pack_block(history.coefficients.values.astype(np.float32), 9), geometry, 9
    )
    batch = SpectralBatch(0, 5, 0, 9, values)
    selected = ResponseBatch(
        response.values.astype(np.complex64),
        response.elastic_values.astype(np.complex64),
        xr.Dataset(),
        response.selection,
    )

    if failure == "dc_response":

        batch = replace(batch, frequency_stop=1, values=values[:1])

    elif failure == "frequency":

        selected = replace(selected, values=selected.values.assign_coords(frequency=np.arange(4)))

    elif failure == "degree":

        selected = replace(
            selected,
            values=selected.values.isel(degree=[1]),
            elastic_values=selected.elastic_values.isel(degree=[1]),
        )

    elif failure == "scale":

        prepared.attrs["centrifugal_stokes_per_radian"] = -1

    elif failure == "pole_dc":

        prepared.anomaly.values[0] = 1

    else:

        selected.elastic_values.loc[{"boundary": "load", "component": "k"}] = 0.5

    with pytest.raises(ValueError):

        replaced = replace_pole_batch(batch, prepared, selected, geometry, spec)
        reestimate_batch(replaced, selected, geometry, spec)


def compact_spectrum_result(
    spectrum: np.ndarray,
    pole_spectrum: xr.Dataset,
    response: LoveNumberResponse,
    geometry: FourierGeometry,
    spec: RunSpec,
    widths: tuple[int, int],
) -> np.ndarray:
    """
    Composes independently bounded pole and re-estimation consumers for a synthetic spectrum.
    """

    result = np.empty_like(spectrum)

    for frequencies in batch_slices(5, widths[0]):

        positive = slice(max(1, frequencies.start) - 1, frequencies.stop - 1)
        selected = None

        if frequencies.stop > 1:

            selected = ResponseBatch(
                response.values.isel(frequency=positive).astype(np.complex64),
                response.elastic_values.astype(np.complex64),
                xr.Dataset(),
                response.selection,
            )

        for modes in batch_slices(9, widths[1]):

            block = SpectralBatch(
                frequencies.start,
                frequencies.stop,
                modes.start,
                modes.stop,
                spectrum[frequencies, modes],
            )
            replaced = replace_pole_batch(block, pole_spectrum, selected, geometry, spec)
            converted = reestimate_batch(replaced, selected, geometry, spec)
            result[frequencies, modes] = converted.values
            assert not np.shares_memory(converted.values, block.values)

    return result


@pytest.mark.parametrize("widths", [(1, 1), (5, 9)])
def test_cf_input_degree_one_is_retained_until_replacement(
    widths: tuple[int, int],
) -> None:
    """
    Retains supplied CF degree one through pole replacement and load re-estimation.
    """

    history, pole, response, spec = synthetic_case()
    spec = replace(
        spec,
        inputs=replace(
            spec.inputs,
            response=replace(response.selection, reference_frame=REFERENCE_FRAME),
            selected_ewh_reference=replace(
                spec.inputs.selected_ewh_reference, reference_frame=REFERENCE_FRAME
            ),
            input_ewh_reference=replace(spec.inputs.input_ewh_reference, reference_frame="CF"),
        ),
        convention=HarmonicConvention(REFERENCE_FRAME),
    )
    history = replace(history, convention=spec.convention)
    response = replace(response, selection=spec.inputs.response)
    geometry = FourierGeometry(9, 2, 0, "2003-01-01", 4, 2, (0, 6))
    prepared = prepare_pole_spectrum(pole, geometry, spec)
    signal = np.sin(2 * np.pi * np.arange(9) / 9)
    history.coefficients.values[:, 0, 1, 0] = 37 * signal
    history.coefficients.values[:, 0, 1, 1] = -19 * signal
    history.coefficients.values[:, 1, 1, 1] = 12 * signal
    potential = spec.inputs.input_ewh_reference.load_potential.copy(deep=True)
    potential.loc[{"degree": 1}] = 0.7
    spec = replace(
        spec,
        inputs=replace(
            spec.inputs,
            input_ewh_reference=replace(spec.inputs.input_ewh_reference, load_potential=potential),
        ),
    )
    actual = replace_pole_tide(history, pole, response, spec)
    expected = real_spectrum(history.coefficients.values)
    np.testing.assert_allclose(actual.coefficients.sel(degree=1), expected[:, :, 1, :])
    estimated = reestimate_load(actual, response, spec)
    xr.testing.assert_identical(
        estimated.coefficients.sel(degree=1), actual.coefficients.sel(degree=1)
    )
    spectrum = forward_block(
        pack_block(history.coefficients.values.astype(np.float32), 9), geometry, 9
    )
    packed = compact_spectrum_result(spectrum, prepared, response, geometry, spec, widths)
    degree_one = mode_indices(2)[:, 1] == 1
    np.testing.assert_array_equal(packed[:, degree_one], spectrum[:, degree_one])
    assert spec.inputs.input_ewh_reference.reference_frame == "CF"
    assert spec.inputs.selected_ewh_reference.reference_frame == REFERENCE_FRAME
    assert np.any(actual.coefficients.sel(degree=1).values != 0)


def test_unknown_input_frame_is_rejected() -> None:
    """
    Rejects undeclared frame changes rather than broadly disabling compatibility guards.
    """

    history, pole, response, spec = synthetic_case()
    spec = replace(
        spec,
        inputs=replace(
            spec.inputs,
            input_ewh_reference=replace(spec.inputs.input_ewh_reference, reference_frame="unknown"),
        ),
    )

    with pytest.raises(ValueError, match="declared input frames"):

        replace_pole_tide(history, pole, response, spec)
