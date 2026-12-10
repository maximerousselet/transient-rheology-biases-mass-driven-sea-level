"""
Verifies packaged historical sources and synthetic history assembly without external products.
"""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.contracts import (
    EwhReference,
    HarmonicConvention,
    HistoryPolicy,
    InputProvenance,
    ModelSelection,
    ReconstructionSettings,
    ResponseSource,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    TimePolicy,
)
from load_models.harmonics import synthesise_grid
from load_models.histories import (
    build_history,
    historical_scalar,
    history_batches,
    history_statistics,
    prepare_history,
    prepare_pole_history,
)
from load_models.history_time import SECONDS_PER_YEAR, build_time_axis, date_seconds
from load_models.inputs import (
    bundled_sources,
    decode_binary_flags,
    load_inputs,
    read_history,
    read_pole,
    verify_source,
)
from load_models.packing import mode_indices
from load_models.spectral import sample_block
from load_models.trends import decimal_years


def synthetic_spec() -> RunSpec:
    """
    Creates explicit synthetic references without claiming real model associations.
    """

    sources = bundled_sources()
    source = sources[0]
    response = ResponseSource(source, source, "synthetic only", True)
    selection = ModelSelection(response, response, "synthetic")
    reference = EwhReference(
        xr.DataArray([0.0], dims="degree"), 6371000, 5514, 1000, source, "synthetic"
    )
    inputs = RunInputs(
        sources,
        selection,
        reference,
        reference,
        "synthetic solid pole",
        "synthetic ocean pole",
    )
    settings = ReconstructionSettings(
        HistoryPolicy("mean", None, None, 0),
        TimePolicy(SECONDS_PER_YEAR / 12),
        SpatialPolicy(1, (0,), (0,), 1e-10),
    )
    return RunSpec("synthetic", "monthly", inputs, HarmonicConvention("synthetic"), settings)


def synthetic_inputs() -> xr.Dataset:
    """
    Supplies monthly coefficients with a known trend and seasonal signal, plus join support.
    """

    dates = np.arange(
        np.datetime64("2002-12"), np.datetime64("2023-02"), dtype="datetime64[M]"
    ) + np.timedelta64(14, "D")
    time = xr.DataArray(dates, dims="observation", coords={"observation": dates})
    years = decimal_years(time).values
    values = np.zeros((len(dates), 2, 2, 2), dtype=np.float64)
    values[:, 0, 0, 0] = 2 * (years - 2003) + np.sin(2 * np.pi * years)
    values[:, 0, 1, 0] = 3 * (years - 2003) + 4
    values[:, 0, 1, 1] = -(years - 2003) + np.cos(2 * np.pi * years)
    result = xr.Dataset(
        {
            "contemporary_coefficients": (
                ("observation", "cs", "degree", "order"),
                values,
                {"units": "mm"},
            ),
            "interpolated": ("observation", np.arange(len(dates)) % 7 == 0),
            "history_mm": ("year", np.arange(119, dtype=float) * 2, {"units": "mm"}),
        },
        coords={
            "observation": dates,
            "cs": ["C", "S"],
            "degree": [0, 1],
            "order": [0, 1],
            "year": np.arange(1900, 2019),
        },
        attrs={"contemporary_product": "filled_mssa"},
    )
    return result


def test_bundled_inputs_outside_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies all original bytes and parses installed assets from another working directory.
    """

    monkeypatch.chdir(tmp_path)
    sources = {source.role: source for source in bundled_sources()}

    for source in sources.values():

        verify_source(source)

    history = read_history(sources["frederikse_csv"], HistoryPolicy("mean", None, None, 0))
    assert history.history_mm.values[0] == 0
    assert history.sizes["year"] == 119
    pole = read_pole(sources["pole_c01"])
    assert pole.pole_x_arcsec.values[0] == -0.008347
    assert pole.pole_y_error_arcsec.attrs["units"] == "arcsec"


@pytest.mark.parametrize("case", ["lower", "upper"])
def test_history_cases(case: str) -> None:
    """
    Exercises the lower and upper source columns without synthetic transformations.
    """

    policy = replace(synthetic_spec().settings.history, history_case=case)
    source = bundled_sources()[0]
    result = read_history(source, policy)
    assert result.history_mm.values[0] == 0
    assert np.isfinite(result.history_mm.values).all()


@pytest.mark.parametrize("case", ["best", "worst"])
def test_removed_history_cases(case: str) -> None:
    """
    Rejects retired affine scenarios rather than interpreting them as source curves.
    """

    policy = replace(synthetic_spec().settings.history, history_case=case)

    with pytest.raises(ValueError, match="mean, lower or upper"):

        read_history(bundled_sources()[0], policy)


def test_monthly_history_immutable_constraints() -> None:
    """
    Keeps monthly variations, flags and trends fixed under fresh historical normalization trials.
    """

    spec = synthetic_spec()
    inputs = synthetic_inputs()
    original = inputs.copy(deep=True)
    first = build_history(spec, inputs, 1)
    second = build_history(spec, inputs, 2)
    xr.testing.assert_identical(inputs, original)
    xr.testing.assert_identical(
        first.constraints.contemporary_trend, second.constraints.contemporary_trend
    )
    xr.testing.assert_identical(
        first.constraints.observation_coefficients,
        second.constraints.observation_coefficients,
    )
    xr.testing.assert_identical(first.constraints.interpolation_flags, inputs.interpolated)
    values = first.coefficients.values
    assert len(values) % 2 == 1
    np.testing.assert_array_equal(values + values[::-1], 0)
    np.testing.assert_allclose(np.mean(values, axis=0), 0, atol=1e-12)
    axis = first.time_axis.coordinates
    assert values.shape[0] == axis.sizes["time"]
    assert axis.attrs["outer_boundary_residual_mm"] == 0
    physical = axis.physical_record.values
    before1900 = physical & (axis.time.values < 0)
    np.testing.assert_array_equal(values[before1900], 0)
    contemporary = axis.contemporary.values
    delta = second.coefficients.values[contemporary] - first.coefficients.values[contemporary]
    expected = second.constraints.join_offsets.values - first.constraints.join_offsets.values
    np.testing.assert_allclose(delta, np.broadcast_to(expected, delta.shape), atol=1e-12)
    np.testing.assert_allclose(
        axis.frequency.values,
        np.fft.fftfreq(len(values), spec.settings.time.time_step_seconds),
    )


def test_time_mapping_and_mass_policy() -> None:
    """
    Reconstructs Gregorian elapsed seconds from bracketing weights and enforces C00 policy.
    """

    spec = synthetic_spec()
    spec = replace(spec, convention=HarmonicConvention("synthetic", "zero"))
    result = build_history(spec, synthetic_inputs(), 1)
    axis = result.time_axis.coordinates
    mapped = (
        axis.time.values[axis.left_index.values] * (1 - axis.right_weight.values)
        + axis.time.values[axis.right_index.values] * axis.right_weight.values
    )
    np.testing.assert_allclose(mapped, date_seconds(axis.observation.values), atol=1e-5)
    np.testing.assert_array_equal(result.coefficients.sel(cs="C", degree=0, order=0).values, 0)
    assert np.unique(np.diff(date_seconds(axis.observation.values))).size > 1


@pytest.mark.parametrize("invalid", ["missing_month", "unfilled", "join", "flags", "denominator"])
def test_monthly_failures(invalid: str) -> None:
    """
    Fails unsupported products and incomplete monthly records before assembly.
    """

    inputs = synthetic_inputs()
    denominator = 1.0

    if invalid == "missing_month":

        inputs = inputs.isel(observation=np.arange(inputs.sizes["observation"]) != 50)

    elif invalid == "unfilled":

        inputs.attrs["contemporary_product"] = "DDK5"

    elif invalid == "join":

        inputs = inputs.isel(observation=slice(1, None))

    elif invalid == "flags":

        inputs["interpolated"] = inputs.interpolated.astype(int)

    else:

        denominator = 0

    with pytest.raises(ValueError):

        build_history(synthetic_spec(), inputs, denominator)


def test_trend_lia_and_endpoint() -> None:
    """
    Supports trend mode and explicit LIA while continuing the Frederikse slope beyond 2018.
    """

    spec = replace(synthetic_spec(), mode="trend")
    inputs = synthetic_inputs()
    result = build_history(spec, inputs, 1)
    assert result.constraints.target_historical_trend_mm_per_year == pytest.approx(2)
    settings = replace(spec.settings, history=HistoryPolicy("mean", 1300, 1400, -50))
    lia = replace(spec, settings=settings)
    times = np.array([-700, -550, 0, 123]) * SECONDS_PER_YEAR
    scalar, slope = historical_scalar(lia, inputs, times)
    assert slope == pytest.approx(2)
    np.testing.assert_allclose(scalar[:3], [0, -25, -50])
    assert scalar[-1] == pytest.approx(196, abs=0.01)


def test_pole_prehistory_and_closure_sensitivity() -> None:
    """
    Preserves constant physical anomalies while varying numerical outer closure duration.
    """

    spec = synthetic_spec()
    pole = read_pole(next(source for source in bundled_sources() if source.role == "pole_c01"))
    # The bundled source ends in 2020: extend only this synthetic fixture, never the source.
    pole = pole.reindex(pole_epoch=np.append(pole.pole_epoch.values, 2024.0), method="ffill")
    expected = (
        np.array([-0.008347 - (55 - 167.7) / 1000, -(0.074499 - (320.5 - 346) / 1000)])
        * np.pi
        / (180 * 3600)
    )

    for bridge_years in (25.0, 50.0, 100.0):

        axis = build_time_axis(
            replace(spec.settings.time, bridge_years=bridge_years),
            synthetic_inputs().observation,
        )
        result = prepare_pole_history(pole, axis)
        selected = axis.coordinates.physical_record & (axis.coordinates.time < 0)
        values = np.column_stack((result.m1.values, result.m2.values))
        np.testing.assert_allclose(
            values[selected.values],
            np.broadcast_to(expected, values[selected.values].shape),
            atol=1e-20,
        )
        np.testing.assert_array_equal(values + values[::-1], 0)
        np.testing.assert_array_equal(values[[0, -1]], 0)


def test_hash_mismatch_and_missing_role(tmp_path: Path) -> None:
    """
    Rejects tampered bytes and incomplete frozen selections before reading scientific products.
    """

    source = bundled_sources()[0]
    altered = tmp_path / "altered.csv"
    altered.write_text("altered", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256"):

        verify_source(replace(source, path=altered))

    with pytest.raises(ValueError, match="Missing frozen"):

        load_inputs(synthetic_spec())


def test_approved_pole_continuation() -> None:
    """
    Continues the original 2020 snapshot with the approved anchored recent trend.
    """

    pole = read_pole(next(source for source in bundled_sources() if source.role == "pole_c01"))
    axis = build_time_axis(synthetic_spec().settings.time, synthetic_inputs().observation)

    original = pole.copy(deep=True)
    prepared = prepare_pole_history(pole, axis)
    assert prepared.attrs["pole_last_observed_year"] == 2020
    assert prepared.attrs["pole_extended_through_year"] >= 2023
    assert np.isfinite(prepared.m1.values).all()
    xr.testing.assert_identical(pole, original)


def test_load_inputs_roundtrip(tmp_path: Path) -> None:
    """
    Loads hashed prepared NetCDFs and original historical bytes without changing native grids.
    """

    spec = synthetic_spec()
    prepared = synthetic_inputs()
    prepared["contemporary_ewh"] = (
        ("observation", "lat", "lon"),
        np.zeros((prepared.sizes["observation"], 1, 1)),
        {"units": "mm"},
    )
    paths = []
    masks = xr.Dataset(
        {
            "ocean": (("quad_lat", "quad_lon"), [[True]]),
            "cell_area_m2": (("quad_lat", "quad_lon"), [[1.0]], {"units": "m2"}),
        },
        coords={"quad_lat": [0.0], "quad_lon": [0.0]},
    )

    for role, dataset in (
        (
            "contemporary",
            prepared.drop_vars("history_mm").rename(observation="time", contemporary_ewh="ewh"),
        ),
        ("spatial_masks", masks),
    ):

        path = tmp_path / f"{role}.nc"
        dataset.to_netcdf(path)
        content = path.read_bytes()
        paths.append(
            InputProvenance(
                path,
                hashlib.sha256(content).hexdigest(),
                len(content),
                role,
                "synthetic",
                (),
            )
        )

    spec = replace(spec, inputs=replace(spec.inputs, sources=spec.inputs.sources + tuple(paths)))
    result, provenance = load_inputs(spec)
    assert provenance == spec.inputs.sources
    assert result.sizes["quad_lat"] == 1
    assert result.sizes["year"] == 119
    xr.testing.assert_equal(result.contemporary_coefficients, prepared.contemporary_coefficients)


def test_native_grid_history_boundary() -> None:
    """
    Exercises native-grid projection followed by the actual history assembly API.
    """

    spec = synthetic_spec()
    inputs = synthetic_inputs()
    grid = synthesise_grid(
        inputs.contemporary_coefficients.rename(observation="time"),
        xr.DataArray([-60.0, 0.0, 60.0], dims="lat"),
        xr.DataArray([-135.0, -45.0, 45.0, 135.0], dims="lon"),
        spec.convention,
    ).rename(time="observation")
    inputs["contemporary_ewh"] = grid
    expected = build_history(spec, inputs, 1)
    result = build_history(spec, inputs.drop_vars("contemporary_coefficients"), 1)
    np.testing.assert_allclose(result.coefficients.values, expected.coefficients.values, atol=1e-12)
    assert result.constraints.observation_coefficients.attrs["rank"] == 4


def test_empty_observation_trend_fixture() -> None:
    """
    Allows an explicitly supplied synthetic trend with no monthly observation claims.
    """

    spec = replace(synthetic_spec(), mode="trend")
    inputs = synthetic_inputs().isel(observation=slice(0, 0))
    trend = xr.DataArray(
        np.zeros((2, 2, 2)),
        dims=("cs", "degree", "order"),
        coords={"cs": ["C", "S"], "degree": [0, 1], "order": [0, 1]},
        attrs={"units": "mm yr-1"},
    )
    trend.loc[{"cs": "C", "degree": 1, "order": 0}] = 3
    inputs["contemporary_trend"] = trend
    result = build_history(spec, inputs, 1)
    assert result.constraints.observation_coefficients.sizes["observation"] == 0
    assert result.constraints.contemporary_trend.sel(cs="C", degree=1, order=0) == 3


@pytest.mark.parametrize("mode", ["trend", "monthly"])
@pytest.mark.parametrize("width", [1, 3, 10])
def test_packed_history_batches(mode: str, width: int) -> None:
    """
    Reconstructs both legacy fixtures by bounded partitions and fresh normalization trials.
    """

    spec = replace(synthetic_spec(), mode=mode)
    inputs = synthetic_inputs()
    original = inputs.copy(deep=True)
    prepared = prepare_history(spec, inputs)
    lookup = mode_indices(spec.settings.spatial.harmonic_limit)
    cosine, degree, order = lookup.T

    for denominator in (1.0, 2.0):

        expected = build_history(spec, inputs, denominator)
        batches = list(history_batches(prepared, denominator, width))
        actual = np.concatenate([batch.values for batch in batches], axis=1)
        assert actual.dtype == np.float32
        assert all(batch.values.shape[1] <= width for batch in batches)
        np.testing.assert_allclose(
            actual,
            expected.coefficients.values[:, cosine, degree, order],
            rtol=2e-6,
            atol=5e-5,
        )
        np.testing.assert_array_equal(actual + actual[::-1], 0)
        np.testing.assert_allclose(
            prepared.join_offsets(denominator),
            expected.constraints.join_offsets.values[cosine, degree, order],
            rtol=2e-6,
            atol=5e-5,
        )
        np.testing.assert_allclose(
            np.concatenate([batch.historical_trend_mm_per_year for batch in batches]),
            history_statistics(prepared, actual),
        )
        sampled = sample_block(actual, prepared.sampling, prepared.geometry)
        assert sampled.shape == (240, 4)
        assert sampled.dtype == np.float32

    xr.testing.assert_identical(inputs, original)
    assert not prepared.observations.flags.writeable


def test_packed_history_avoids_legacy_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Rejects accidental full-history assembly and verifies independent transferred batches.
    """

    def forbidden(*unused_args: object, **unused_kwargs: object) -> None:
        """
        Fails any attempt to use the legacy full-history allocator.
        """

        raise AssertionError("Legacy history allocation is forbidden.")

    monkeypatch.setattr("load_models.histories.forward_history", forbidden)
    monkeypatch.setattr("load_models.histories.extend_series", forbidden)
    prepared = prepare_history(synthetic_spec(), synthetic_inputs())
    iterator = history_batches(prepared, 1, 1)
    first = next(iterator)
    snapshot = first.values.copy()
    second = next(iterator)
    assert not np.shares_memory(first.values, second.values)
    np.testing.assert_array_equal(first.values, snapshot)

    with pytest.raises(ValueError, match="denominator"):

        next(history_batches(prepared, 0))

    with pytest.raises(ValueError, match="width"):

        next(history_batches(prepared, 1, 0))


@pytest.mark.parametrize("invalid", [[0, 2], [-1, 1], [0.0, 1.0]])
def test_serialized_flags(invalid: list[float]) -> None:
    """
    Decodes binary integer flags and rejects invalid or undeclared representations.
    """

    flags = xr.DataArray(np.array([0, 1], dtype=np.int8), dims="observation")
    decoded = decode_binary_flags(flags)
    assert decoded.dtype == bool
    np.testing.assert_array_equal(decoded.values, [False, True])
    np.testing.assert_array_equal(flags.values, [0, 1])

    with pytest.raises(ValueError, match="zero/one"):

        decode_binary_flags(xr.DataArray(invalid))


def test_packed_history_mass_lia_and_gaps() -> None:
    """
    Preserves zero mass, LIA scaling, missing trend epochs and independent historical slopes.
    """

    spec = replace(
        synthetic_spec(), mode="trend", convention=HarmonicConvention("synthetic", "zero")
    )
    spec = replace(
        spec, settings=replace(spec.settings, history=HistoryPolicy("mean", 1300, 1400, -50))
    )
    inputs = synthetic_inputs().isel(observation=np.arange(0, 242, 2))
    prepared = prepare_history(spec, inputs)
    batch = next(history_batches(prepared, 2, 4))
    np.testing.assert_array_equal(batch.values[:, 0], 0)
    assert prepared.observations.shape[0] == inputs.sizes["observation"]
    np.testing.assert_array_equal(prepared.sampling.right_weight, 0)
    selected = prepared.axis.coordinates.historical.values
    dates = np.datetime64("1900-01-01", "s") + prepared.geometry.seconds[selected].astype(
        "timedelta64[s]"
    )
    years = decimal_years(xr.DataArray(dates, dims="time")).values
    expected = np.polyfit(years - years.mean(), batch.values[selected], 1)[0]
    np.testing.assert_allclose(batch.historical_trend_mm_per_year, expected, atol=1e-12)
    reference = build_history(spec, inputs, 2)
    cosine, degree, order = mode_indices(1).T
    np.testing.assert_allclose(
        batch.values,
        reference.coefficients.values[:, cosine, degree, order],
        rtol=3e-6,
        atol=5e-5,
    )
