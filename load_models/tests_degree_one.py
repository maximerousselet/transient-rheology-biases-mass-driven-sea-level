"""
Verifies complex ocean solves, independent area integrals and spectral stage composition.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.contracts import (
    BatchPolicy,
    EwhReference,
    HarmonicConvention,
    HistoryPolicy,
    InputProvenance,
    LoveNumberResponse,
    ModelSelection,
    ReconstructionSettings,
    ResponseBatch,
    ResponseSource,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    StageDiagnostics,
    StageResult,
    TimePolicy,
)
from load_models.degree_one import (
    invert_degree_one,
    invert_packed_degree_one,
    solve_ocean_system,
)
from load_models.harmonics import cell_areas, select_ocean, synthesise_grid
from load_models.packing import pack_block, unpack_block
from load_models.response_io import REFERENCE_FRAME
from load_models.spectral import FourierGeometry, OwnedSpectrum, SamplingPlan


def inversion_fixture() -> tuple[StageResult, LoveNumberResponse, xr.Dataset, RunSpec]:
    """
    Builds a phase-sensitive full spectrum on an independent global quadrature.
    """

    source = InputProvenance(Path("/synthetic"), "synthetic", 0, "fixture", "analytic", ())
    response_source = ResponseSource(source, source, "analytic fixture", False)
    model = ModelSelection(response_source, replace(response_source, elastic=True), REFERENCE_FRAME)
    reference = EwhReference(
        xr.DataArray([-1.0, 0.0, -0.2, -0.2], dims="degree", coords={"degree": np.arange(4)}),
        6371000,
        5514,
        1000,
        source,
        REFERENCE_FRAME,
    )
    lat = xr.DataArray(np.arange(-80, 90, 20), dims="lat")
    lon = xr.DataArray(np.arange(0, 360, 20), dims="lon")
    areas = cell_areas(lat, lon, reference.earth_radius_m)
    selection = select_ocean(
        xr.zeros_like(areas).assign_attrs(units="mm yr-1"),
        xr.ones_like(areas, dtype=bool),
        areas,
    ).rename(leakage_selection="degree_one_selection")
    spec = RunSpec(
        "synthetic",
        "trend",
        RunInputs((source,), model, reference, reference, "synthetic", "synthetic"),
        HarmonicConvention(REFERENCE_FRAME),
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0),
            TimePolicy(1.0),
            SpatialPolicy(3, tuple(lat.values), tuple(lon.values), 1e-10),
        ),
    )
    values = np.zeros((5, 2, 4, 4), dtype=np.complex128)
    values[1, 0, 2, 0] = 2 + 3j
    values[2, 1, 3, 2] = -1 + 0.2j
    values[1:3, 0, 1, 0] = 999 + 3j
    values[-2:] = values[2:0:-1].conj()
    coefficients = xr.DataArray(
        values,
        dims=("frequency", "cs", "degree", "order"),
        coords={
            "frequency": np.fft.fftfreq(5),
            "cs": ["C", "S"],
            "degree": np.arange(4),
            "order": np.arange(4),
        },
        attrs={"units": "mm"},
    )
    coefficients.frequency.attrs["units"] = "Hz"
    response = xr.DataArray(
        np.zeros((2, 3, 3, 3), dtype=np.complex128),
        dims=("frequency", "degree", "boundary", "component"),
        coords={
            "frequency": [0.2, 0.4],
            "degree": [1, 2, 3],
            "boundary": ["load", "shear", "potential"],
            "component": ["h", "l", "k"],
        },
    )
    response.loc[{"boundary": "load", "component": "h"}] = 0.3 + 0.15j
    response.loc[{"degree": [2, 3], "boundary": "load", "component": "k"}] = -0.2 + 0.05j

    return (
        StageResult(
            "reestimation",
            coefficients,
            StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
            spec.convention,
            reference,
            (source,),
        ),
        LoveNumberResponse(
            response, response.isel(frequency=0, drop=True).real, model, xr.Dataset()
        ),
        selection,
        spec,
    )


def test_prescribed_complex_solution() -> None:
    """
    Recovers all four prescribed unknowns with unequal areas and checks weighted normal equations.
    """

    rng = np.random.default_rng(29)
    matrix = rng.normal(size=(30, 4)).astype(np.complex128) * (1 + 0.3j)
    expected = np.array([1 + 2j, -3 + 0.1j, 0.5 - 4j, 2j])
    areas = np.linspace(1, 10, 30)
    actual, residual, singular = solve_ocean_system(matrix, matrix @ expected, areas, 1e-10)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    assert singular.size == 4
    np.testing.assert_allclose(matrix.conj().T @ (areas * residual), 0, atol=1e-11)


@pytest.mark.parametrize("failure", ["rank", "budget", "area", "finite"])
def test_reject_invalid_system(failure: str) -> None:
    """
    Rejects singular geometry, inadequate budgets and invalid numerical inputs.
    """

    matrix = np.eye(4, dtype=np.complex128)
    areas = np.ones(4)
    budget = 1e-30 if failure == "budget" else 1e-10

    if failure == "rank":

        matrix[:, 3] = 0

    elif failure == "area":

        areas[0] = 0

    elif failure == "finite":

        matrix[0, 0] = np.nan

    with pytest.raises((ValueError, np.linalg.LinAlgError)):

        solve_ocean_system(matrix, np.ones(4, dtype=np.complex128), areas, budget)


def test_spectral_stage_and_integrals() -> None:
    """
    Checks conjugacy, TN-14 preservation, immutable inputs and independent area integrals.
    """

    stage, response, selection, spec = inversion_fixture()
    original = stage.coefficients.copy(deep=True)
    result = invert_degree_one(stage, response, selection, spec)
    xr.testing.assert_identical(stage.coefficients, original)
    np.testing.assert_array_equal(result.coefficients.values[:, :, 2:], original.values[:, :, 2:])
    np.testing.assert_allclose(
        result.coefficients.values[1:3], result.coefficients.values[:2:-1].conj()
    )
    assert np.max(abs(result.coefficients.sel(degree=1).values)) < 0.1
    assert np.all(result.diagnostics.values["rank"].values[1:] == 4)
    geoid = result.diagnostics.auxiliary.geoid
    vertical = result.diagnostics.auxiliary.vertical_displacement
    fields = synthesise_grid(
        geoid - vertical - result.coefficients,
        selection.lat,
        selection.lon,
        spec.convention,
    )
    # The constant ocean column gives: geoid - displacement - EWH = D - residual.
    residual = result.diagnostics.auxiliary.ocean_residual
    uniform = result.diagnostics.auxiliary.ocean_uniform
    np.testing.assert_allclose(
        fields.values[1:3].reshape(2, -1),
        uniform.values[1:3, None] - residual.values[1:3],
        atol=1e-14,
    )
    areas = selection.cell_area_m2.values
    mean = np.sum(fields.values[1:3] * areas, axis=(1, 2)) / areas.sum()
    np.testing.assert_allclose(mean, uniform.values[1:3], atol=1e-14)
    # Analytic degree-one harmonics integrate to zero on this symmetric global grid.
    degree_one = result.coefficients.copy(deep=True)
    degree_one.loc[{"degree": [0, 2, 3]}] = 0
    spatial = synthesise_grid(degree_one, selection.lat, selection.lon, spec.convention)
    np.testing.assert_allclose(
        np.sum(spatial.values * areas, axis=(1, 2)) / areas.sum(), 0, atol=1e-14
    )
    assert not np.array_equal(geoid.values[1].imag, np.zeros_like(geoid.values[1].imag))


@pytest.mark.parametrize("failure", ["frame", "coverage", "conjugacy", "mask", "k1"])
def test_stage_failures(failure: str) -> None:
    """
    Fails inconsistent frames, missing frequency coverage, asymmetric spectra and invalid masks.
    """

    stage, response, selection, spec = inversion_fixture()

    if failure == "frame":

        stage = replace(stage, convention=HarmonicConvention("CF"))

    elif failure == "coverage":

        response = replace(response, values=response.values.isel(frequency=[0]))

    elif failure == "conjugacy":

        stage.coefficients.values[-1, 0, 2, 0] += 1j

    elif failure == "mask":

        selection.degree_one_selection.values[:] = False

    else:

        response.values.loc[{"degree": 1, "boundary": "load", "component": "k"}] = 0.1

    with pytest.raises(ValueError):

        invert_degree_one(stage, response, selection, spec)


def test_regional_ocean_independent_equations() -> None:
    """
    Verifies nonzero degree-one recovery against analytic trigonometric ocean equations.
    """

    stage, response, selection, spec = inversion_fixture()
    selection.degree_one_selection.values[:] = (selection.lat.values[:, None] > -30) & (
        selection.lon.values[None, :] < 220
    )
    selection.ocean.values[:] = selection.degree_one_selection.values
    result = invert_degree_one(stage, response, selection, spec)
    latitude, longitude = np.meshgrid(
        np.deg2rad(selection.lat.values),
        np.deg2rad(selection.lon.values),
        indexing="ij",
    )
    mask = selection.degree_one_selection.values
    basis = np.sqrt(3) * np.column_stack(
        (
            np.sin(latitude)[mask],
            (np.cos(latitude) * np.cos(longitude))[mask],
            (np.cos(latitude) * np.sin(longitude))[mask],
        )
    )
    matrix = np.column_stack(
        (-(1000 / 5514 * (1 - (0.3 + 0.15j)) - 1) * basis, np.ones(mask.sum()))
    )
    forcing_factor = 3 * (1000 / 5514) / 5 * (1 - 0.2 + 0.05j - 0.3 - 0.15j) - 1
    target = forcing_factor * (2 + 3j) * np.sqrt(5) / 2 * (3 * np.sin(latitude[mask]) ** 2 - 1)
    weights = np.sqrt(selection.cell_area_m2.values[mask])
    expected = np.linalg.lstsq(matrix * weights[:, None], target * weights, rcond=None)[0]
    actual = np.append(
        result.diagnostics.auxiliary.degree_one.values[1],
        result.diagnostics.auxiliary.ocean_uniform.values[1],
    )
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert np.linalg.norm(actual[:3]) > 1
    np.testing.assert_allclose(
        matrix.conj().T @ (weights**2 * (matrix @ actual - target)) / np.sum(weights**2),
        0,
        atol=1e-14,
    )
    # Translating both h and k leaves the sea-level scalar 1+k-h unchanged.
    np.testing.assert_allclose(1 + (0.2 + 0.1j) - (0.5 + 0.25j), 1 - (0.3 + 0.15j))


@pytest.mark.parametrize("width", [1, 2, 9])
def test_packed_ocean_outputs(width: int) -> None:
    """
    Matches dated complex-response residuals to the four-column legacy equation across batches.
    """

    stage, response, selection, spec = inversion_fixture()
    spec = replace(
        spec,
        settings=replace(
            spec.settings,
            spatial=replace(spec.settings.spatial, conditioning_relative_error_budget=1e-4),
        ),
    )
    response.values.loc[{"frequency": 0.4, "boundary": "load", "component": "h"}] = 0.1 - 0.25j
    response.values.loc[
        {"frequency": 0.4, "degree": [2, 3], "boundary": "load", "component": "k"}
    ] = complex(-0.1, 0.08)
    stage.coefficients.values[0, 0, 2, 0] = 0.8
    selection.degree_one_selection.values[:] = (selection.lat.values[:, None] > -30) & (
        selection.lon.values[None, :] < 220
    )
    original = stage.coefficients.values.copy()
    legacy = invert_degree_one(stage, response, selection, spec)
    geometry = FourierGeometry(5, 1.0, 0.0, "2003-01-01", 2, 2, (0.0, 1.0))
    sampling = SamplingPlan(
        np.array(["2003-01-01T00:00:00", "2003-01-01T00:00:01"], dtype="datetime64[s]"),
        np.array([0, 0]),
        np.array([0.0, 1.0]),
    )
    packed = pack_block(stage.coefficients.values[:3].astype(np.complex64), 3)
    workspace = OwnedSpectrum(packed)

    def response_at(frequencies: np.ndarray) -> ResponseBatch:
        """
        Borrows only the explicitly requested selected frequencies.
        """

        selected = response.values.sel(frequency=frequencies).astype(np.complex64)
        return ResponseBatch(
            selected,
            response.elastic_values.astype(np.complex64),
            xr.Dataset(),
            response.selection,
        )

    actual = invert_packed_degree_one(
        workspace,
        response_at,
        selection,
        spec,
        geometry,
        sampling,
        BatchPolicy(width, width, width),
    )
    assert workspace.values is None
    assert actual.spectrum.values is packed
    np.testing.assert_array_equal(stage.coefficients.values, original)
    np.testing.assert_allclose(
        unpack_block(packed, 3, 3), legacy.coefficients.values[:3], atol=2e-6, rtol=2e-6
    )

    for name, legacy_name in (("geoid", "geoid"), ("obd", "vertical_displacement")):

        np.testing.assert_allclose(
            actual.fields[name].values.reshape(2, -1),
            pack_block(
                np.real(np.fft.ifft(legacy.diagnostics.auxiliary[legacy_name].values, axis=0))[
                    :2
                ].astype(np.float32),
                2,
            ),
            atol=2e-6,
        )
        assert actual.fields[name].dtype == np.float32

    np.testing.assert_allclose(
        actual.fields.residual,
        np.real(np.fft.ifft(legacy.diagnostics.auxiliary.ocean_residual.values, axis=0))[:2],
        atol=2e-6,
    )
    assert actual.diagnostics.condition.dims == ("positive_frequency",)
    assert actual.fields.residual.dtype == np.float32


def test_single_precision_ocean_guard() -> None:
    """
    Applies the actual solve precision to the declared conditioning budget.
    """

    matrix = np.eye(4, dtype=np.complex64)
    target = np.ones(4, dtype=np.complex64)

    with pytest.raises(np.linalg.LinAlgError, match="conditioning"):

        solve_ocean_system(matrix, target, np.ones(4), 1e-10)

    actual, unused_residual, unused_singular = solve_ocean_system(matrix, target, np.ones(4), 1e-4)
    assert actual.dtype == np.complex64
    np.testing.assert_array_equal(actual, target)
