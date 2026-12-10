"""
Verifies harmonic projection, fixed masks and reference-aware serial leakage on synthetic inputs.
"""

from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

from load_models import leakage, regular_harmonics
from load_models.contracts import (
    BatchPolicy,
    EwhReference,
    HarmonicConvention,
    InputProvenance,
    ModelSelection,
    ResponseBatch,
    ResponseSource,
    StageDiagnostics,
    StageResult,
    TimeAxis,
)
from load_models.harmonics import (
    analyse_grid,
    analyse_packed,
    cell_areas,
    convert_ewh_reference,
    harmonic_basis,
    select_ocean,
    synthesise_grid,
    synthesise_packed,
)
from load_models.leakage import (
    apply_ddk,
    apply_packed_ddk,
    correct_leakage,
    correct_packed_spectrum,
    load_ddk_kernel,
    to_time_domain,
)
from load_models.packing import pack_block, unpack_block
from load_models.spectral import FourierGeometry, OwnedSpectrum


def geometry_roundtrip(
    values: np.ndarray, lat: xr.DataArray, lon: xr.DataArray, area: xr.DataArray
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """
    Exercises the public separated transforms at the caller's original precision.
    """

    field = regular_harmonics.synthesis(values, lat.values, lon.values)
    projected, diagnostics = regular_harmonics.analysis(
        field, lat.values, lon.values, area.values, 4, 0.01
    )
    return field, projected, diagnostics


@pytest.mark.parametrize("precision", ["float32", "float64", "complex64", "complex128"])
def test_scoped_geometry_reuse(precision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reuses one recurrence across synthesis and analysis without changing scientific arrays.
    """

    lat, lon, area = quadrature()
    values = coefficients(4, 2).values.astype(precision)

    if np.iscomplexobj(values):

        values *= 1 + 0.5j

    expected = geometry_roundtrip(values, lat, lon, area)
    original = regular_harmonics.associated_polynomials
    calls: list[int] = []

    def counted(latitude: np.ndarray, limit: int) -> dict[tuple[int, int], np.ndarray]:
        """
        Counts actual geometry construction without replacing the numerical recurrence.
        """

        calls.append(limit)
        return original(latitude, limit)

    monkeypatch.setattr(regular_harmonics, "associated_polynomials", counted)

    with regular_harmonics.geometry_scope() as cache:

        for _ in range(2):

            actual = geometry_roundtrip(values, lat, lon, area)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            assert actual[2] == expected[2]

        assert calls == [4]
        arrays = [
            array
            for orders in cache.synthesis.values()
            for order in orders
            for array in (order.basis, order.cosine, order.sine)
        ]
        arrays.extend(
            array
            for geometry in cache.analysis.values()
            for order in geometry.orders
            for array in (order.basis, order.angular, order.weights)
        )
        assert all(not array.flags.writeable for array in arrays)

    regular_harmonics.synthesis(values, lat.values, lon.values)
    assert calls == [4, 4]
    assert area.values.flags.writeable


def test_geometry_keys_and_scope_restoration() -> None:
    """
    Separates changed coordinates, precisions and weights and restores failed nested scopes.
    """

    lat, lon, area = quadrature()
    precision = np.dtype("float32")

    with regular_harmonics.geometry_scope():

        prepared = regular_harmonics.synthesis_geometry(lat.values, lon.values, 4, precision)
        assert (
            regular_harmonics.synthesis_geometry(lat.values.copy(), lon.values.copy(), 4, precision)
            is prepared
        )

        with pytest.raises(RuntimeError, match="Nested scope"):

            with regular_harmonics.geometry_scope():

                assert (
                    regular_harmonics.synthesis_geometry(lat.values, lon.values, 4, precision)
                    is not prepared
                )
                raise RuntimeError("Nested scope failed.")

        assert (
            regular_harmonics.synthesis_geometry(lat.values, lon.values, 4, precision) is prepared
        )

        for changed_lat, changed_lon, limit, dtype in (
            (lat.values + 0.125, lon.values, 4, precision),
            (lat.values, lon.values + 0.125, 4, precision),
            (lat.values.astype(np.float32), lon.values, 4, precision),
            (lat.values, lon.values, 3, precision),
            (lat.values, lon.values, 4, np.dtype("float64")),
        ):

            assert (
                regular_harmonics.synthesis_geometry(changed_lat, changed_lon, limit, dtype)
                is not prepared
            )

        geometry = regular_harmonics.latitude_geometry(
            lat.values, lon.values, area.values, 4, precision
        )
        changed = area.values.copy()
        changed[0] *= 2
        updated = regular_harmonics.latitude_geometry(lat.values, lon.values, changed, 4, precision)
        assert updated is not geometry
        assert not np.array_equal(updated.weights, geometry.weights)

    assert (
        regular_harmonics.synthesis_geometry(lat.values, lon.values, 4, precision) is not prepared
    )


def quadrature(spacing: int = 20) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Supplies a global midpoint grid and exact spherical cell areas.
    """

    lat = xr.DataArray(np.arange(90 - spacing / 2, -90, -spacing), dims="lat")
    lon = xr.DataArray(np.arange(-180 + spacing / 2, 180, spacing), dims="lon")

    return lat, lon, cell_areas(lat, lon, 6371000)


def coefficients(limit: int = 3, count: int = 3) -> xr.DataArray:
    """
    Creates finite triangular time coefficients with deterministic random amplitudes.
    """

    values = np.random.default_rng(42).normal(size=(count, 2, limit + 1, limit + 1))
    invalid = np.arange(limit + 1)[None, :] > np.arange(limit + 1)[:, None]
    values[:, :, invalid] = 0
    values[:, 1, :, 0] = 0

    return xr.DataArray(
        values,
        dims=("time", "cs", "degree", "order"),
        coords={
            "time": np.arange(count),
            "cs": ["C", "S"],
            "degree": np.arange(limit + 1),
            "order": np.arange(limit + 1),
        },
        attrs={"units": "mm"},
    )


def reference(limit: int = 3, potential: float = 0.0) -> EwhReference:
    """
    Uses a declared synthetic reference including intentionally singular unused degree zero.
    """

    provenance = InputProvenance(Path("/synthetic"), "synthetic", 0, "fixture", "analytic", ())
    load = xr.DataArray(
        [-1.0] + [potential] * limit, dims="degree", coords={"degree": np.arange(limit + 1)}
    )

    return EwhReference(load, 6371000, 5514, 1000, provenance, "synthetic")


def kernel(limit: int = 3, attenuation: float = 1.0) -> xr.Dataset:
    """
    Creates a labelled Stokes operator with optional uniform high-degree attenuation.
    """

    matrix = np.broadcast_to(
        np.eye(limit + 1) * attenuation, (2, limit + 1, limit + 1, limit + 1)
    ).copy()

    return xr.Dataset(
        data_vars={
            "matrix": xr.DataArray(matrix, dims=("cs", "order", "output_degree", "input_degree"))
        },
        coords={
            "cs": ["C", "S"],
            "order": np.arange(limit + 1),
            "input_degree": np.arange(limit + 1),
            "output_degree": np.arange(limit + 1),
        },
        attrs={"domain": "dimensionless Stokes", "level": 7},
    )


def stage(payload: xr.DataArray) -> StageResult:
    """
    Creates a synthetic preceding stage without external inputs or output writes.
    """

    return StageResult(
        "degree_one",
        payload,
        StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
        HarmonicConvention("synthetic"),
        reference(payload.sizes["degree"] - 1),
        (),
    )


def test_analytic_basis_and_projection() -> None:
    """
    Recovers all degree-eight modes and checks degree-one signs independently.
    """

    lat, lon, area = quadrature()
    matrix, indices = harmonic_basis(lat, lon, 8)
    phi, longitude = np.meshgrid(np.deg2rad(lat.values), np.deg2rad(lon.values), indexing="ij")
    np.testing.assert_allclose(
        matrix[:, indices.index((0, 1, 0))], (np.sqrt(3) * np.sin(phi)).ravel()
    )
    np.testing.assert_allclose(
        matrix[:, indices.index((1, 1, 1))], (np.sqrt(3) * np.cos(phi) * np.sin(longitude)).ravel()
    )
    source = coefficients(8)
    grid = synthesise_grid(source, lat, lon, HarmonicConvention("synthetic"))
    recovered = analyse_grid(grid, area, 8, HarmonicConvention("synthetic"))
    np.testing.assert_allclose(recovered.values, source.values, atol=2e-14)
    assert recovered.attrs["projection_rank"] == 81
    assert recovered.attrs["projection_condition"] < 3

    with pytest.raises(np.linalg.LinAlgError):

        analyse_grid(grid, area, 9, HarmonicConvention("synthetic"))

    grid.attrs["conditioning_relative_error_budget"] = 1e-20

    with pytest.raises(np.linalg.LinAlgError):

        analyse_grid(grid, area, 8, HarmonicConvention("synthetic"))


def test_areas_mass_policy_and_projection_residual() -> None:
    """
    Integrates global area and reports unresolved content instead of hiding coarse projection.
    """

    lat, lon, area = quadrature()
    np.testing.assert_allclose(area.sum(), 4 * np.pi * 6371000**2, rtol=2e-16)
    source = coefficients(8)
    grid = synthesise_grid(source, lat, lon, HarmonicConvention("synthetic"))
    projection = analyse_grid(grid, area, 2, HarmonicConvention("synthetic", "zero"))
    assert np.all(projection.sel(cs="C", degree=0, order=0) == 0)
    assert projection.attrs["projection_rms_mm"] > 1
    assert projection.attrs["removed_c00_max_mm"] > 0

    with pytest.raises(ValueError):

        cell_areas(lat, xr.DataArray([-180, 180], dims="lon"), 1)


def test_reference_and_noncommuting_ddk() -> None:
    """
    Proves degree mixing occurs in Stokes and leaves low degrees and source arrays untouched.
    """

    source = coefficients()
    original = source.copy(deep=True)
    converted = convert_ewh_reference(source, reference(), reference(potential=-0.5))
    np.testing.assert_allclose(converted.sel(degree=[1, 2, 3]), 2 * source.sel(degree=[1, 2, 3]))
    np.testing.assert_array_equal(converted.sel(degree=0), source.sel(degree=0))
    mixing = kernel()
    mixing.matrix.values[0, 0, 2, 3] = 0.4
    filtered = apply_ddk(source, mixing, reference())
    expected = source.sel(cs="C", degree=2, order=0) + 0.4 * 5 / 7 * source.sel(
        cs="C", degree=3, order=0
    )
    np.testing.assert_allclose(filtered.sel(cs="C", degree=2, order=0), expected)
    np.testing.assert_allclose(filtered.sel(degree=[0, 1]), source.sel(degree=[0, 1]))
    xr.testing.assert_identical(source, original)

    with pytest.raises(ValueError):

        apply_ddk(source, mixing, reference(potential=-1))

    with pytest.raises(ValueError):

        apply_ddk(source, kernel(2), reference())

    with pytest.raises(ValueError):

        load_ddk_kernel(reference().provenance, 6)


def test_selection_threshold_and_leakage_identity() -> None:
    """
    Excludes equality and holds the trend mask fixed while monthly amplitudes change.
    """

    _, _, area = quadrature()
    trend = xr.zeros_like(area)
    trend.attrs = {"units": "mm yr-1"}
    trend.values[0, :3] = [-12, 12, 13]
    ocean = xr.ones_like(area, dtype=bool)
    selection = select_ocean(trend, ocean, area)
    assert not selection.leakage_selection.values[0, :3].any()
    source = coefficients()
    # With every cell selected, identity filtering leaves a spatially uniform load unchanged.
    source.values[:] = 0
    source.values[:, 0, 0, 0] = [-20, 3, 90]
    selection = select_ocean(trend * 0, ocean, area)
    result = correct_leakage(stage(source), selection, kernel())
    np.testing.assert_allclose(result.coefficients, source, atol=2e-13)
    xr.testing.assert_identical(
        result.diagnostics.masks.leakage_selection, selection.leakage_selection
    )


def test_forward_correction_sign_and_linearity() -> None:
    """
    Reduces spurious ocean signal for a known positive land step with a fixed linear mask.
    """

    lat, lon, area = quadrature(10)
    ocean = xr.DataArray(
        np.broadcast_to(lon.values > 0, area.shape), dims=("lat", "lon"), coords=area.coords
    )
    field = xr.where(ocean, 0.0, 100.0).expand_dims(time=[0.0]).transpose("time", "lat", "lon")
    field.attrs = {"units": "mm"}
    source = analyse_grid(field, area, 8, HarmonicConvention("synthetic"))
    operator = kernel(8, attenuation=0.4)
    observed = apply_ddk(source, operator, reference(8))
    trend = xr.zeros_like(area)
    trend.attrs = {"units": "mm yr-1"}
    selection = select_ocean(trend, ocean, area)
    result = correct_leakage(stage(observed), selection, operator)
    before = synthesise_grid(observed, lat, lon, HarmonicConvention("synthetic"))
    after = synthesise_grid(result.coefficients, lat, lon, HarmonicConvention("synthetic"))
    # The true ocean field is zero. Reversing the correction sign increases this error.
    assert float((after**2 * area).where(ocean, 0).sum()) < (
        0.25 * float((before**2 * area).where(ocean, 0).sum())
    )
    doubled = observed * 2
    doubled.attrs = observed.attrs.copy()
    np.testing.assert_allclose(
        correct_leakage(stage(doubled), selection, operator).coefficients,
        2 * result.coefficients,
        atol=2e-13,
    )
    np.testing.assert_array_equal(
        apply_ddk(source, operator, reference(8)).sel(degree=0), source.sel(degree=0)
    )


def test_inverse_fft_phase_and_failures() -> None:
    """
    Recovers a phase-sensitive real time signal and rejects broken conjugacy or irregular time.
    """

    source = coefficients(count=9)
    spectrum = xr.DataArray(
        np.fft.fft(source.values, axis=0),
        dims=("frequency", "cs", "degree", "order"),
        coords={
            "frequency": np.fft.fftfreq(9),
            "cs": source.cs,
            "degree": source.degree,
            "order": source.order,
        },
        attrs={"units": "mm"},
    )
    axis = TimeAxis(
        xr.Dataset(coords={"time": np.arange(9, dtype=float), "frequency": np.fft.fftfreq(9)}),
        "synthetic",
    )
    result = to_time_domain(stage(spectrum), axis)
    np.testing.assert_allclose(result.coefficients, source, atol=1e-15)
    spectrum.values[1, 0, 1, 1] += 1j

    with pytest.raises(ValueError):

        to_time_domain(stage(spectrum), axis)


def test_native_grid_complex_projection() -> None:
    """
    Recovers complex harmonics on the native one-degree grid without a refinement study.
    """

    lat, lon, area = quadrature(1)
    source = coefficients(count=3).rename(time="frequency").astype(np.complex128)
    source.values *= 1 + 0.4j
    grid = synthesise_grid(source, lat, lon, HarmonicConvention("synthetic"))
    recovered = analyse_grid(grid, area, 3, HarmonicConvention("synthetic"))
    np.testing.assert_allclose(recovered, source, atol=2e-14)


@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("complex_field", [False, True])
@pytest.mark.parametrize("mass", ["preserve", "zero"])
def test_packed_spatial_precision(
    complex_field: bool, mass: Literal["preserve", "zero"], irregular: bool
) -> None:
    """
    Retains single precision, normalization and mass policy through bounded spatial round trips.
    """

    lat, lon, areas = quadrature()

    if irregular:

        lon = lon + 0.3 * np.sin(np.deg2rad(lon))
        areas = cell_areas(lat, lon, 6371000)

    convention = HarmonicConvention("synthetic", mass_convention=mass)
    source = coefficients().values.astype(np.complex64 if complex_field else np.float32)

    if complex_field:

        source *= 1 + 0.3j

    packed = pack_block(source, 3)
    original = packed.copy()
    grid = synthesise_packed(packed, lat, lon, convention, 3)
    actual, diagnostics = analyse_packed(grid, areas, 3, convention, 3, 1e-4)
    assert actual.dtype == source.dtype
    assert grid.dtype == source.dtype
    np.testing.assert_array_equal(packed, original)

    if mass == "zero":

        packed[:, 0] = 0

    np.testing.assert_allclose(actual, packed, atol=2e-6)
    assert diagnostics["rank"] == 16


@pytest.mark.parametrize("width", [1, 2, 7])
@pytest.mark.parametrize("grid_bytes", [1, leakage.LEAKAGE_GRID_BYTES])
def test_positive_leakage_matches_time(
    width: int, grid_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies fixed-mask frequency correction commutes with the complete odd-record inverse FFT.
    """

    lon, areas = quadrature()[1:]
    source = coefficients(count=5)
    selection = select_ocean(
        xr.zeros_like(areas).assign_attrs(units="mm yr-1"),
        xr.DataArray(
            np.broadcast_to(lon.values > 0, areas.shape), dims=areas.dims, coords=areas.coords
        ),
        areas,
    )
    trial = StageResult(
        "degree_one",
        source,
        StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
        HarmonicConvention("synthetic"),
        reference(),
        (),
    )
    expected = correct_leakage(trial, selection, kernel(3))
    spectrum = np.fft.rfft(pack_block(source.values.astype(np.float32), 5), axis=0)
    original = spectrum.copy()
    owned = OwnedSpectrum(spectrum)
    correction = Mock(wraps=leakage.correct_packed_leakage)
    monkeypatch.setattr(leakage, "LEAKAGE_GRID_BYTES", grid_bytes)
    monkeypatch.setattr(leakage, "correct_packed_leakage", correction)
    corrected = correct_packed_spectrum(
        owned,
        selection,
        kernel(3),
        reference(),
        HarmonicConvention("synthetic"),
        BatchPolicy(width, 3 * width, width),
        1e-4,
    )
    assert max(len(call.args[0]) for call in correction.call_args_list) == min(
        len(original), width if grid_bytes == 1 else 3 * width
    )
    assert owned.values is None
    assert corrected.values is spectrum
    actual = np.fft.irfft(spectrum, n=5, axis=0)
    np.testing.assert_allclose(unpack_block(actual, 3, 5), expected.coefficients, atol=4e-6)
    assert not np.array_equal(original, spectrum)


def test_packed_spatial_bounds() -> None:
    """
    Rejects spatial requests exceeding their explicit block bound before grid synthesis.
    """

    lat, lon, areas = quadrature()
    packed = pack_block(coefficients().values.astype(np.float32), 3)

    with pytest.raises(ValueError, match="bounded"):

        synthesise_packed(packed, lat, lon, HarmonicConvention("synthetic"), 2)

    with pytest.raises(ValueError, match="bounded"):

        analyse_packed(
            np.zeros((3, *areas.shape), np.float32),
            areas,
            3,
            HarmonicConvention("synthetic"),
            2,
            1e-4,
        )


@pytest.mark.parametrize("imaginary", [0.0, 0.03])
def test_selected_response_ddk_mixing(imaginary: float) -> None:
    """
    Checks degree mixing against the physical Stokes forward equation, including temporal phase.
    """

    source = coefficients(count=2).rename(time="frequency").astype(np.complex128)
    source = source.assign_coords(frequency=[0.2, 0.4])
    potential = xr.DataArray(
        [
            [0.0, -0.2 + imaginary * 1j, -0.4 + imaginary * 2j],
            [0.0, -0.1 + imaginary * 2j, -0.3 + imaginary * 3j],
        ],
        dims=("frequency", "degree"),
        coords={"frequency": source.frequency, "degree": [1, 2, 3]},
    )
    operator = kernel()
    operator.matrix.values[:, :3, 2, 3] = 0.1
    operator.matrix.values[:, :3, 3, 2] = 0.2
    actual = apply_ddk(source, operator, reference(), potential)
    expected = source.copy(deep=True)
    direct = 1000 * 6371000 * 5514 / (3 * 1000)
    scales = direct * np.array([5, 7]) / (1 + potential.values[:, 1:])

    for cs in range(2):

        for order in range(3):

            stokes = source.values[:, cs, 2:4, order] / scales
            expected.values[:, cs, 2:4, order] = (
                stokes @ operator.matrix.values[cs, order, 2:4, 2:4].T
            ) * scales

    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-15)
    assert np.max(abs(actual.values - apply_ddk(source, operator, reference()).values)) > 0.01
    packed = pack_block(source.values.astype(np.complex64), 2)
    compact = apply_packed_ddk(packed, operator, reference(), 2, potential)
    np.testing.assert_allclose(unpack_block(compact, 3, 2), expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_array_equal(actual.values[:, :, :2], source.values[:, :, :2])

    with pytest.raises(ValueError, match="spectral frequencies"):

        apply_ddk(source.rename(frequency="time").real, operator, reference(), potential)

    potential.values[:, 1] = -1

    with pytest.raises(ValueError, match="singular"):

        apply_ddk(source, operator, reference(), potential)


def selected_leakage_case() -> tuple[StageResult, xr.Dataset, xr.Dataset, xr.DataArray]:
    """
    Supplies a complete complex response, mixed DDK degrees and a partial ocean.
    """

    unused_lat, lon, areas = quadrature()
    source = coefficients(count=5)
    selection = select_ocean(
        xr.zeros_like(areas).assign_attrs(units="mm yr-1"),
        xr.DataArray(
            np.broadcast_to(lon.values > 0, areas.shape), dims=areas.dims, coords=areas.coords
        ),
        areas,
    )
    operator = kernel()
    operator.matrix.values[:, :3, 2, 3] = 0.1
    operator.matrix.values[:, :3, 3, 2] = 0.2
    frequencies = np.fft.fftfreq(5)
    spectrum = source.rename(time="frequency").copy(data=np.fft.fft(source.values, axis=0))
    spectrum = spectrum.assign_coords(frequency=frequencies)
    positive = np.array([[0, -0.2 + 0.02j, -0.4 + 0.03j], [0, -0.1 + 0.03j, -0.3 + 0.01j]])
    potential = xr.DataArray(
        np.concatenate((np.zeros((1, 3)), positive, positive[::-1].conj())),
        dims=("frequency", "degree"),
        coords={"frequency": frequencies, "degree": [1, 2, 3]},
    )
    trial = StageResult(
        "degree_one",
        spectrum,
        StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
        HarmonicConvention("synthetic"),
        reference(),
        (),
    )
    return trial, selection, operator, potential


def selected_leakage_response(potential: xr.DataArray, requested: np.ndarray) -> ResponseBatch:
    """
    Labels synthetic load responses without introducing body-tide forcing.
    """

    provenance = reference().provenance
    response_source = ResponseSource(provenance, provenance, "synthetic", False)
    model = ModelSelection(response_source, response_source, "synthetic")
    values = np.zeros((len(requested), 3, 3, 3), np.complex64)
    values[:, :, 0, 2] = potential.sel(frequency=requested).values
    labelled = xr.DataArray(
        values,
        dims=("frequency", "degree", "boundary", "component"),
        coords={
            "frequency": requested,
            "degree": [1, 2, 3],
            "boundary": ["load", "shear", "potential"],
            "component": ["h", "l", "k"],
        },
    )
    labelled.frequency.attrs["units"] = "Hz"
    elastic = xr.zeros_like(labelled.isel(frequency=0, drop=True))
    return ResponseBatch(labelled, elastic, xr.Dataset(), model)


@pytest.mark.parametrize("width", [1, 2, 7])
def test_selected_spectral_leakage_matches_compact(width: int) -> None:
    """
    Compares complete-record convolution paths with degree mixing, nonzero DC and fixed masks.
    """

    trial, selection, operator, potential = selected_leakage_case()
    spectrum = trial.coefficients

    def response_at(requested: np.ndarray) -> ResponseBatch:
        """
        Supplies exact selected load responses for the requested partition.
        """

        return selected_leakage_response(potential, requested)

    expected = correct_leakage(trial, selection, operator, potential)
    np.testing.assert_array_equal(expected.coefficients.values[0], spectrum.values[0])
    np.testing.assert_allclose(
        expected.coefficients.values[1:3], expected.coefficients.values[:2:-1].conj(), atol=1e-13
    )
    geometry = FourierGeometry(5, 1, 0, "1900-01-01", 2, 2, (0, 1))
    packed = pack_block(spectrum.values[:3].astype(np.complex64), 3)
    corrected = correct_packed_spectrum(
        OwnedSpectrum(packed),
        selection,
        operator,
        reference(),
        HarmonicConvention("synthetic"),
        BatchPolicy(width, width, width),
        1e-4,
        response_at,
        geometry,
    ).take()
    np.testing.assert_allclose(
        unpack_block(corrected, 3, 3), expected.coefficients.values[:3], rtol=3e-6, atol=5e-6
    )
    np.testing.assert_array_equal(
        corrected[0], pack_block(spectrum.values[:1].astype(np.complex64), 1)[0]
    )


def real_stokes_ddk_reference(
    forward: xr.DataArray,
    operator: xr.Dataset,
    reference_value: EwhReference,
    potential: xr.DataArray,
) -> xr.DataArray:
    """
    Convolves conversions around DDK applied explicitly to real Stokes time samples.
    """

    direct = (
        1000
        * reference_value.earth_radius_m
        * reference_value.earth_density_kg_m3
        / (3 * reference_value.water_density_kg_m3)
    )
    scale = (
        np.broadcast_to(
            direct * (2 * forward.degree.values + 1), (len(forward), forward.sizes["degree"])
        )
        .astype(complex)
        .copy()
    )
    scale[:, 1:] /= 1 + potential.values
    stokes = np.fft.ifft(np.fft.fft(forward.values, axis=0) / scale[:, None, :, None], axis=0)
    assert np.max(abs(np.imag(stokes))) < 1e-20
    filtered = np.real(stokes).copy()

    for cs in range(2):

        for order in range(forward.sizes["order"]):

            start = max(2, order)
            filtered[:, cs, start:, order] = (
                np.real(stokes)[:, cs, start:, order]
                @ operator.matrix.values[cs, order, start:, start:].T
            )

    converted = np.fft.ifft(np.fft.fft(filtered, axis=0) * scale[:, None, :, None], axis=0)
    assert np.max(abs(np.imag(converted))) < 1e-13
    return forward.copy(data=np.real(converted))


def time_leakage_reference(
    trial: StageResult, selection: xr.Dataset, operator: xr.Dataset, potential: xr.DataArray
) -> xr.DataArray:
    """
    Builds the leakage correction entirely on real time grids except for conversion convolutions.
    """

    temporal = trial.coefficients.rename(frequency="time").copy(
        data=np.real(np.fft.ifft(trial.coefficients.values, axis=0))
    )
    field = synthesise_grid(temporal, selection.lat, selection.lon, trial.convention)
    weights = selection.cell_area_m2.where(selection.leakage_selection, 0)
    uniform = (field * weights).sum(("lat", "lon")) / weights.sum()
    forward = xr.where(selection.leakage_selection, uniform, field).transpose("time", "lat", "lon")
    baseline = xr.where(selection.leakage_selection, uniform, xr.where(selection.ocean, 0, field))
    coefficients_value = analyse_grid(
        forward.assign_attrs(units="mm"), selection.cell_area_m2, 3, trial.convention
    )
    filtered = real_stokes_ddk_reference(
        coefficients_value, operator, trial.ewh_reference, potential
    )
    updated = field + xr.where(selection.ocean, -1, 1) * (
        synthesise_grid(filtered, selection.lat, selection.lon, trial.convention) - baseline
    )
    return analyse_grid(
        updated.assign_attrs(units="mm"), selection.cell_area_m2, 3, trial.convention
    )


def test_spectral_leakage_equals_real_stokes_time_correction() -> None:
    """
    Verifies that spectral execution reproduces spatial DDK applied to real Stokes time histories.
    """

    trial, selection, operator, potential = selected_leakage_case()
    # Zero DC isolates the response-bearing signal from the explicit unchanged-DC policy.
    trial.coefficients.values[0] = 0
    expected = time_leakage_reference(trial, selection, operator, potential)
    actual = correct_leakage(trial, selection, operator, potential)
    converted = np.fft.ifft(actual.coefficients.values, axis=0)
    assert np.max(abs(np.imag(converted))) < 1e-13
    np.testing.assert_allclose(np.real(converted), expected.values, rtol=0, atol=1e-12)
