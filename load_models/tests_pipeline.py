"""
Exercises real reconstruction composition and normalization guards with synthetic inputs only.
"""

from dataclasses import replace
from pathlib import Path
from typing import Literal, get_args
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_love_numbers import pinned

from load_models import pipeline
from load_models.contracts import (
    BatchPolicy,
    CompactRunResult,
    EwhReference,
    HarmonicConvention,
    HistoryPolicy,
    InputProvenance,
    LoadHistory,
    LoveNumberResponse,
    ModelSelection,
    NormalizationPolicy,
    NormalizationReport,
    NormalizationStep,
    ReconstructionSettings,
    ResponseSource,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    StageName,
    StageResult,
    TimePolicy,
)
from load_models.figure_products import (
    buffered_ocean,
    correction_audit,
    correction_panels,
    map_trends,
    ocean_mean_series,
    residual_trends,
)
from load_models.harmonics import cell_areas, ewh_stokes_factor, select_ocean, synthesise_packed
from load_models.histories import build_history
from load_models.history_time import SECONDS_PER_YEAR
from load_models.inputs import bundled_sources, read_history
from load_models.ocean import coastal_ocean
from load_models.packing import mode_indices
from load_models.pipeline import (
    NormalizationFailure,
    corrected_trend,
    run_compact_pipeline,
    run_pipeline,
    run_trial,
    stagnation_count,
)
from load_models.pole_preparation import CENTRIFUGAL_SCALE, IERS_POLE_MODEL
from load_models.response_io import REFERENCE_FRAME, load_response
from load_models.trends import compute_time_trend, decimal_years


def pipeline_spec(monthly: bool) -> RunSpec:
    """
    Uses a degree-two load, exact zero pole, identity DDK and a well-resolved ocean geometry.
    """

    source = InputProvenance(Path("synthetic"), "0" * 64, 0, "synthetic", "analytic", ())
    response_source = ResponseSource(source, source, "synthetic only", True)
    selection = ModelSelection(response_source, response_source, REFERENCE_FRAME)
    reference = EwhReference(
        xr.DataArray([0.0, 0.0], dims="degree", coords={"degree": [1, 2]}),
        earth_radius_m=6371000,
        earth_density_kg_m3=5514,
        water_density_kg_m3=1000,
        provenance=source,
        reference_frame=REFERENCE_FRAME,
    )
    lat = xr.DataArray([-60.0, -30.0, 0.0, 30.0, 60.0], dims="lat")
    lon = xr.DataArray(np.arange(0.0, 360.0, 45.0), dims="lon")
    spec = RunSpec(
        "synthetic-pipeline",
        "monthly" if monthly else "trend",
        RunInputs(
            (source,),
            selection,
            reference,
            reference,
            "synthetic removed",
            "synthetic retained",
        ),
        HarmonicConvention(REFERENCE_FRAME),
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0),
            TimePolicy(SECONDS_PER_YEAR, plateau_start_year=1890, bridge_years=2),
            SpatialPolicy(2, tuple(lat.values), tuple(lon.values), 1e-10),
        ),
    )
    return spec


def pipeline_case(
    monthly: bool = False,
) -> tuple[RunSpec, xr.Dataset, LoveNumberResponse, xr.Dataset]:
    """
    Prepares immutable synthetic history, response and identity-filter inputs.
    """

    spec = pipeline_spec(monthly)
    lat = xr.DataArray(list(spec.settings.spatial.quadrature_latitudes), dims="lat")
    lon = xr.DataArray(list(spec.settings.spatial.quadrature_longitudes), dims="lon")
    dates = np.arange(np.datetime64("2002-12"), np.datetime64("2023-02"), dtype="datetime64[M]")
    dates = dates + np.timedelta64(14, "D")
    years = decimal_years(xr.DataArray(dates, dims="observation")).values
    values = np.zeros((len(dates), 2, 3, 3))
    values[:, 0, 0, 0] = 2 * (years - 2003)
    values[:, 0, 2, 0] = 0.1 * (years - 2003)
    inputs = xr.Dataset(
        {
            "contemporary_coefficients": xr.Variable(
                ("observation", "cs", "degree", "order"), values, attrs={"units": "mm"}
            ),
            "interpolated": ("observation", np.arange(len(dates)) % 7 == 0),
            "history_mm": ("year", 2 * np.arange(119, dtype=float), {"units": "mm"}),
            "ocean": (("lat", "lon"), np.ones((5, 8), dtype=bool)),
            "cell_area_m2": cell_areas(lat, lon, spec.inputs.input_ewh_reference.earth_radius_m),
        },
        coords={
            "observation": dates,
            "cs": ["C", "S"],
            "degree": [0, 1, 2],
            "order": [0, 1, 2],
            "year": np.arange(1900, 2019),
        },
        attrs={"contemporary_product": "filled_mssa" if monthly else "ddk5"},
    )
    history = build_history(spec, inputs, 1)
    time = history.coefficients.time

    attach_pole(inputs, time, spec)
    frequencies = history.time_axis.coordinates.frequency.values
    response_values = xr.DataArray(
        np.zeros(((len(frequencies) - 1) // 2, 2, 3, 3), dtype=np.complex128),
        coords=[
            ("frequency", frequencies[frequencies > 0]),
            ("degree", [1, 2]),
            ("boundary", ["load", "shear", "potential"]),
            ("component", ["h", "l", "k"]),
        ],
    )
    response = LoveNumberResponse(
        response_values,
        response_values.isel(frequency=0, drop=True).copy(),
        spec.inputs.response,
        xr.Dataset(),
    )
    matrix = np.zeros((2, 3, 3, 3))
    matrix[:, :, 2, 2] = 1
    kernel = xr.Dataset(
        {"matrix": (("cs", "order", "output_degree", "input_degree"), matrix)},
        coords={
            "cs": ["C", "S"],
            "order": [0, 1, 2],
            "output_degree": [0, 1, 2],
            "input_degree": [0, 1, 2],
        },
        attrs={
            "domain": "dimensionless Stokes",
            "level": 7 if monthly else 5,
            "sha256": "synthetic",
        },
    )
    return spec, inputs, response, kernel


def attach_pole(inputs: xr.Dataset, time: xr.DataArray, spec: RunSpec) -> None:
    """
    Attaches explicitly prepared zero corrections to the synthetic FFT axis.
    """

    for name in ("m1", "m2", "conventional_c21", "conventional_s21"):

        units = "rad" if name in ("m1", "m2") else "1"

        inputs[name] = xr.DataArray(
            np.zeros(time.size),
            dims="time",
            coords={"time": time},
            attrs={"units": units},
        )

    inputs.attrs.update(
        signs="m1=x-xs; m2=-(y-ys)",
        correction_action="removed_from_input",
        correction_provenance=spec.inputs.pole_correction_provenance,
        centrifugal_stokes_per_radian=1e-3,
    )


def test_synthetic_pipeline_fresh_trials() -> None:
    """
    Runs every real stage, verifies trial rebuilding, and reaches the historical target.
    """

    spec, inputs, response, kernel = pipeline_case()
    original = inputs.copy(deep=True)
    first = run_trial(spec, inputs, response, kernel, 1)
    second = run_trial(spec, inputs, response, kernel, 2)
    repeated = run_trial(spec, inputs, response, kernel, 1)
    assert tuple(stage.stage for stage in first) == get_args(StageName)
    xr.testing.assert_identical(first[-1].coefficients, repeated[-1].coefficients)
    assert not first[0].coefficients.identical(second[0].coefficients)
    axis = build_history(spec, inputs, 1).time_axis
    np.testing.assert_allclose(
        corrected_trend(first[0].coefficients, axis, False),
        corrected_trend(second[0].coefficients, axis, False),
        atol=1e-12,
    )
    result = run_pipeline(spec, inputs, response, kernel)
    assert result.normalization.converged
    assert abs(result.normalization.steps[-1].residual_mm_per_year) <= 0.001
    xr.testing.assert_identical(inputs, original)
    assert result.stages[2].diagnostics.values.attrs["load_ratio_applications"] == 1
    assert result.stages[-1].diagnostics.values.attrs["leakage_iterations"] == 1
    assert all(
        step.degree_one_mask_sha256 and step.leakage_mask_sha256
        for step in result.normalization.steps
    )


def test_monthly_outputs_and_constraints() -> None:
    """
    Retains original monthly constraints while exposing corrected fields and their fitted trend.
    """

    spec, inputs, response, kernel = pipeline_case(monthly=True)
    result = run_pipeline(spec, inputs, response, kernel)
    assert result.products.monthly_ewh.sizes["monthly_date"] == 240
    np.testing.assert_array_equal(
        result.products.original_observation_coefficients,
        inputs.contemporary_coefficients,
    )
    np.testing.assert_array_equal(result.products.interpolated, inputs.interpolated)
    assert "approximates M-SSA" in result.products.attrs["observation_operator_limit"]
    assert np.isfinite(result.products.monthly_ewh).all()
    trend_result = run_pipeline(replace(spec, mode="trend"), inputs, response, kernel)
    np.testing.assert_array_equal(
        result.stages[-1].diagnostics.masks.leakage_selection,
        trend_result.stages[-1].diagnostics.masks.leakage_selection,
    )
    # Physical-time interpolation introduces small Gregorian-calendar differences.
    np.testing.assert_allclose(
        result.products.contemporary_trend,
        trend_result.products.contemporary_trend,
        atol=2e-4,
    )


@pytest.mark.parametrize("failure", ["stagnation", "invalid_ratio"])
def test_normalization_failures(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercises stagnation and invalid signed updates with retained evidence.
    """

    spec, inputs, response, kernel = pipeline_case()

    if failure == "stagnation":

        # Control only the measured trend to isolate the stagnation guard from the physics.
        def constant_trend(unused_stage: object, unused_history: object) -> xr.Dataset:
            """
            Returns an unchanging positive processed trend for the termination test.
            """

            return xr.Dataset({"historical_ocean_mean_trend": 1.0})

        monkeypatch.setattr(pipeline, "trend_products", constant_trend)
        spec = replace(
            spec,
            settings=replace(spec.settings, normalization=NormalizationPolicy(stagnation_trials=1)),
        )

    else:

        inputs.contemporary_coefficients.values *= -1

    with pytest.raises(NormalizationFailure) as caught:

        run_pipeline(spec, inputs, response, kernel)

    assert caught.value.report.reason == failure
    assert not caught.value.report.converged
    assert caught.value.report.steps


def test_anelastic_trial_and_mass_policy() -> None:
    """
    Composes frequency-dependent complex responses through the same API with zero spatial mass.
    """

    spec, inputs, response, kernel = pipeline_case()
    spec = replace(spec, convention=replace(spec.convention, mass_convention="zero"))
    response.values.loc[{"degree": 2, "boundary": "load", "component": "k"}] = -0.1 + 0.02j
    stages = run_trial(spec, inputs, response, kernel, 1)
    assert np.isfinite(stages[-1].coefficients).all()
    np.testing.assert_array_equal(stages[-1].coefficients.sel(cs="C", degree=0, order=0), 0)
    assert np.any(stages[2].diagnostics.auxiliary.reestimation_ratio.values.imag != 0)


def test_pipeline_rejects_wrong_kernel_and_pole_axis() -> None:
    """
    Fails explicit integration boundaries before producing a reconstruction.
    """

    spec, inputs, response, kernel = pipeline_case()
    kernel.attrs["level"] = 7

    with pytest.raises(ValueError, match="DDK level"):

        run_trial(spec, inputs, response, kernel, 1)

    kernel.attrs["level"] = 5
    inputs = inputs.assign_coords(time=inputs.time.values + 1)

    with pytest.raises(ValueError, match="time mapping"):

        run_trial(spec, inputs, response, kernel, 1)


def test_pipeline_prepares_declared_conventional_correction() -> None:
    """
    Composes the approved automatic IERS preparation through the actual reconstruction stages.
    """

    spec, inputs, response, kernel = pipeline_case()
    inputs = inputs.drop_vars(["conventional_c21", "conventional_s21"])
    inputs.attrs.update(
        conventional_pole_model=IERS_POLE_MODEL, correction_provenance=IERS_POLE_MODEL
    )
    spec = replace(spec, inputs=replace(spec.inputs, pole_correction_provenance=IERS_POLE_MODEL))
    inputs.m1.values[:] = 1e-6 * np.sin(np.arange(inputs.sizes["time"]) * 0.1)
    stages = run_trial(spec, inputs, response, kernel, 1)
    expected = np.fft.fft(-CENTRIFUGAL_SCALE * 0.3077 * inputs.m1.values)
    expected[0] = 0
    np.testing.assert_allclose(
        stages[1].diagnostics.auxiliary.conventional_pole_stokes.sel(cs="C"),
        expected,
        atol=1e-22,
    )
    assert stages[1].diagnostics.values.attrs["correction_provenance"] == IERS_POLE_MODEL


def compact_case(
    tmp_path: Path, monthly: bool = False, elastic: bool = False
) -> tuple[RunSpec, xr.Dataset, xr.Dataset, xr.Dataset]:
    """
    Loads pinned synthetic ALNA JSON with coverage over the complete small FFT geometry.
    """

    spec, inputs, unused_response, kernel = pipeline_case(monthly)
    sources = []

    for name, is_elastic in (("selected", elastic), ("elastic", True)):

        values = np.zeros((2, 3, 3), np.complex64)

        if not is_elastic:

            values[:, 0, 2] = [-0.02 + 0.01j, -0.03 + 0.02j]

        model = {
            "solid_earth_parameters": {
                "model": {
                    "component_parameters": {
                        "viscous_component": not is_elastic,
                        "transient_component": False,
                    }
                }
            },
            "love_numbers": {
                "real": {"1": np.zeros_like(values.real).tolist(), "2": values.real.tolist()},
                "imag": {"1": np.zeros_like(values.real).tolist(), "2": values.imag.tolist()},
            },
        }
        sources.append(
            ResponseSource(
                pinned(tmp_path / f"{name}.json", model),
                pinned(tmp_path / f"{name}_periods.json", {"1": [0.1, 10000], "2": [0.1, 10000]}),
                "Analytic synthetic pair.",
                is_elastic,
            )
        )

    selection = ModelSelection(sources[0], sources[1], REFERENCE_FRAME)
    spatial = replace(spec.settings.spatial, conditioning_relative_error_budget=0.01)
    spec = replace(
        spec,
        inputs=replace(spec.inputs, response=selection),
        settings=replace(spec.settings, spatial=spatial),
    )
    return spec, inputs, load_response(selection, compact=True), kernel


@pytest.mark.parametrize("monthly,threshold", [(False, 6.0), (True, 12.0)])
def test_compact_general_pipeline(tmp_path: Path, monthly: bool, threshold: float) -> None:
    """
    Composes complex responses with full-history normalization under different batch partitions.
    """

    spec, inputs, source, kernel = compact_case(tmp_path, monthly)
    spec = replace(
        spec,
        settings=replace(
            spec.settings,
            initial_normalization=2,
            time=replace(
                spec.settings.time,
                time_step_seconds=(
                    spec.settings.time.time_step_seconds if monthly else SECONDS_PER_YEAR / 3
                ),
            ),
            spatial=replace(spec.settings.spatial, threshold_mm_per_year=threshold),
        ),
    )
    inputs = inputs.drop_dims("time")
    attach_pole(inputs, build_history(spec, inputs, 1).coefficients.time, spec)
    original = inputs.copy(deep=True)
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    other = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(9, 73, 29))
    assert result.normalization.converged
    assert len(result.normalization.steps) >= 2
    assert result.payload.fields.history.dtype == np.float32
    assert result.payload.observations.sizes["date"] == 240

    if monthly:

        assert len(result.sampling.dates) == 240

    else:

        assert len(result.sampling.dates) == 60
        np.testing.assert_array_equal(result.sampling.right_weight, 0)
        seconds = result.geometry.seconds[result.sampling.left_index]
        dates = np.datetime64(result.geometry.origin, "s") + seconds.astype("timedelta64[s]")
        np.testing.assert_array_equal(result.sampling.dates, dates)

    assert result.payload.native_grid is not None
    np.testing.assert_array_equal(result.payload.native_grid.date, result.sampling.dates)
    assert result.geometry.sample_count > len(result.sampling.dates)
    assert spec.settings.spatial.threshold_mm_per_year == threshold
    assert result.spec.scientific.settings.spatial.threshold_mm_per_year == threshold
    assert all(
        result.payload.masks[name].attrs["threshold_mm_per_year"] == threshold
        for name in ("degree_one", "leakage")
    )
    xr.testing.assert_identical(inputs, original)

    for name in result.payload.fields:

        np.testing.assert_allclose(
            result.payload.fields[name], other.payload.fields[name], rtol=5e-5, atol=5e-5
        )


def test_compact_stagnation_precision() -> None:
    """
    Counts float32-scale jitter as stagnation without relaxing the scientific residual tolerance.
    """

    steps = (
        NormalizationStep(1, 1.0, 1.0100001, 0.0100001, "mask", "mask"),
        NormalizationStep(2, 1.0, 1.01, 0.01, "mask", "mask"),
    )
    report = NormalizationReport(1.0, steps, False, "trial_limit")
    assert stagnation_count(report, 2, float(np.spacing(np.float32(1)))) == 3
    assert stagnation_count(report, 2) == 0
    improved = replace(steps[-1], processed_trend_mm_per_year=1.005, residual_mm_per_year=0.005)
    report = replace(report, steps=(steps[0], improved))
    assert stagnation_count(report, 2, float(np.spacing(np.float32(1)))) == 0


def compact_final_trend(result: CompactRunResult, inputs: xr.Dataset) -> tuple[np.ndarray, float]:
    """
    Fits the final physical field and independently integrates its geographic ocean mean.
    """

    years = decimal_years(result.payload.fields.date).values
    elapsed = years - years.mean()
    slope = np.sum(result.payload.fields.leakage.values * elapsed[:, None, None], axis=0) / np.sum(
        elapsed**2
    )
    grid = synthesise_packed(
        slope.reshape(1, -1).astype(np.float32),
        inputs.lat,
        inputs.lon,
        result.spec.scientific.convention,
        1,
    )[0]
    area = np.where(inputs.ocean.values, inputs.cell_area_m2.values, 0)
    return slope, float(np.sum(grid * area) / area.sum())


def frederikse_result(
    spec: RunSpec,
    inputs: xr.Dataset,
    source: xr.Dataset,
    kernel: xr.Dataset,
    case: Literal["mean", "lower", "upper"],
) -> tuple[float, float, xr.Dataset, np.ndarray]:
    """
    Normalizes a real Frederikse curve through both numerical paths with fixed recent observations.
    """

    selected = replace(
        spec,
        settings=replace(spec.settings, history=replace(spec.settings.history, history_case=case)),
    )
    trial_inputs = inputs.copy(deep=True)
    historical = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    trial_inputs["history_mm"] = read_history(historical, selected.settings.history).history_mm
    response = replace(pipeline_case(spec.mode == "monthly")[2], selection=selected.inputs.response)
    reference = run_pipeline(selected, trial_inputs, response, kernel)
    compact = run_compact_pipeline(selected, trial_inputs, source, kernel, BatchPolicy(9, 73, 29))
    area = inputs.cell_area_m2.where(inputs.ocean, 0)
    v1_mean = float((reference.products.contemporary_trend * area).sum() / area.sum())
    slope, compact_mean = compact_final_trend(compact, inputs)
    assert reference.normalization.converged and compact.normalization.converged
    print(
        "Frederikse",
        selected.mode,
        case,
        "v1 final ocean mm/year",
        v1_mean,
        "compact final ocean mm/year",
        compact_mean,
        "denominator",
        compact.normalization.steps[-1].denominator,
    )
    return v1_mean, compact_mean, compact.payload.masks, slope


@pytest.mark.parametrize("monthly", [False, True])
def test_frederikse_elastic_final_invariance(tmp_path: Path, monthly: bool) -> None:
    """
    Varies bundled history cases through final normalized elastic fields on synthetic geography.
    """

    spec, inputs, source, kernel = compact_case(tmp_path, monthly, elastic=True)
    inputs.ocean.values[:2] = False
    kernel.matrix.values *= 0.8
    results = [
        frederikse_result(spec, inputs, source, kernel, case) for case in ("mean", "lower", "upper")
    ]
    np.testing.assert_allclose([result[0] for result in results], results[0][0], rtol=0, atol=1e-11)
    np.testing.assert_allclose([result[1] for result in results], results[0][1], rtol=0, atol=5e-5)
    np.testing.assert_allclose(
        [result[1] for result in results], [result[0] for result in results], rtol=0, atol=5e-5
    )

    for result in results[1:]:

        for name in ("degree_one", "leakage"):

            np.testing.assert_array_equal(result[2][name], results[0][2][name])

        np.testing.assert_allclose(result[3], results[0][3], rtol=0, atol=5e-5)


@pytest.mark.parametrize("compact", [False, True])
def test_three_trials_reuse_first_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact: bool
) -> None:
    """
    Stops after three nonconvergent trials while selecting each scientific mask only once.
    """

    spec, inputs, response, kernel = pipeline_case()
    source = xr.Dataset()

    if compact:

        spec, inputs, source, kernel = compact_case(tmp_path)

    target = build_history(spec, inputs, 1).constraints.target_historical_trend_mm_per_year
    selections = Mock(wraps=pipeline.select_ocean)
    monkeypatch.setattr(pipeline, "select_ocean", selections)

    if compact:

        monkeypatch.setattr(
            pipeline.CompactPipeline, "historical_mean", Mock(return_value=2 * target)
        )

    else:

        original = pipeline.trend_products

        def measured_trend(stage: StageResult, history: LoadHistory) -> xr.Dataset:
            """
            Keeps the real stages while forcing an unmet convergence target.
            """

            products = original(stage, history)
            products["historical_ocean_mean_trend"] = 2 * target
            return products

        monkeypatch.setattr(pipeline, "trend_products", measured_trend)

    result = (
        run_compact_pipeline(spec, inputs, source, kernel)
        if compact
        else run_pipeline(spec, inputs, response, kernel)
    )
    report = result.normalization
    assert not report.converged
    assert report.reason == "trial_limit"
    assert len(report.steps) == 3
    assert report.steps[-1].processed_trend_mm_per_year == 2 * target
    assert selections.call_count == 2
    assert len({step.degree_one_mask_sha256 for step in report.steps}) == 1
    assert len({step.leakage_mask_sha256 for step in report.steps}) == 1


def test_degree_one_is_retained_through_earlier_pipeline_stages(tmp_path: Path) -> None:
    """
    Retains all three CF coefficients until the dedicated inversion replaces them.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    spec = replace(
        spec,
        inputs=replace(
            spec.inputs,
            input_ewh_reference=replace(spec.inputs.input_ewh_reference, reference_frame="CF"),
        ),
    )
    years = decimal_years(inputs.observation).values - 2003
    inputs.contemporary_coefficients.values[:, 0, 1, 0] = 0.2 * years
    inputs.contemporary_coefficients.values[:, 0, 1, 1] = -0.1 * years
    inputs.contemporary_coefficients.values[:, 1, 1, 1] = 0.3 * years
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    degree_one = mode_indices(spec.settings.spatial.harmonic_limit)[:, 1] == 1
    fields = result.payload.fields
    original = fields.history.values.reshape(len(fields.date), -1)[:, degree_one]
    assert np.any(original != 0)

    for name in ("pole_tide", "reestimation"):

        np.testing.assert_array_equal(
            fields[name].values.reshape(len(fields.date), -1)[:, degree_one], original
        )

    assert not np.allclose(
        fields.degree_one.values.reshape(len(fields.date), -1)[:, degree_one], original
    )

    legacy_fields = fields.copy(deep=True)
    legacy_fields.pole_tide.values.reshape(len(fields.date), -1)[:, degree_one] = 0
    diagnostics = result.payload.diagnostics.copy(deep=True)
    diagnostics.attrs.pop("input_degree_one_policy")
    legacy = replace(
        result, payload=replace(result.payload, fields=legacy_fields, diagnostics=diagnostics)
    )
    trends = map_trends(legacy, legacy.payload)
    np.testing.assert_allclose(
        trends.pole_tide - trends.pole_before, trends.pole_pattern, atol=2e-5, rtol=2e-5
    )
    assert correction_audit(legacy)["pole_after_reference_alignment_outside_21_mm"] < 1e-4


def test_final_load_figure_products_and_exact_stage_links(tmp_path: Path) -> None:
    """
    Verifies harmonic-fit synthesis, area means, stage order and differences on a real small run.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    trends = map_trends(result, result.payload)
    series = ocean_mean_series(result, result.payload)
    assert_residual_recovery(result, kernel)
    grid = result.payload.native_grid
    assert grid is not None
    expected_trend = compute_time_trend(grid, time_dim="date").trend
    np.testing.assert_allclose(trends.leakage.values, expected_trend.values, atol=1e-5, rtol=1e-5)
    weights = np.where(result.payload.masks.ocean_buffered, result.payload.masks.area, 0)
    expected_mean = np.sum(grid.values * weights, axis=(1, 2)) / weights.sum()
    np.testing.assert_allclose(series["load"].values, expected_mean, atol=1e-5, rtol=1e-5)
    panels = correction_panels({"Elastic": trends, "Anelastic": trends})
    assert result.payload.diagnostics.attrs["input_degree_one_policy"] == "retain_until_replacement"
    xr.testing.assert_identical(panels["pole-replacement"][0][1], trends.pole_before)
    np.testing.assert_allclose(
        trends.pole_tide - trends.pole_before, trends.pole_pattern, atol=2e-5, rtol=2e-5
    )
    assert len(panels["correctionless"]) == 1
    assert len(panels["leakage"]) == 8
    assert all(
        len(value) == 6
        for name, value in panels.items()
        if name not in ("correctionless", "leakage")
    )
    xr.testing.assert_identical(panels["degree-one"][0][1], trends.reestimation)
    xr.testing.assert_identical(panels["leakage"][0][1], trends.degree_one)
    np.testing.assert_allclose(
        panels["reestimation"][2][1],
        trends.reestimation - trends.pole_tide,
        atol=2e-5,
        rtol=2e-5,
    )
    assert_harmonic_patterns(result, trends)
    assert_pole_pattern(result, trends)
    np.testing.assert_array_equal(panels["leakage"][3][1], np.zeros_like(trends.leakage))
    np.testing.assert_array_equal(panels["leakage"][7][1], np.zeros_like(trends.leakage))
    np.testing.assert_array_equal(
        panels["degree-one-side-products"][2][1], np.zeros_like(trends.geoid)
    )
    np.testing.assert_array_equal(
        buffered_ocean(result, result.payload.masks.ocean, 0),
        result.payload.masks.ocean,
    )
    changed = result.payload.fields.copy(deep=True)
    changed.pole_tide.values[:, 1, 0] += 1
    altered = replace(result, payload=replace(result.payload, fields=changed))
    assert correction_audit(altered)["pole_outside_21_mm"] >= 1


def test_coastal_buffer_preserves_geographic_mask(tmp_path: Path) -> None:
    """
    Excludes near-coast water for display without editing the stored geographic ocean.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    coast = pinned(
        tmp_path / "coast.geojson",
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
    )
    spec = replace(
        spec, inputs=replace(spec.inputs, sources=(replace(coast, role="spatial_geometry"),))
    )
    result = replace(result, spec=replace(result.spec, scientific=spec))
    ocean = xr.DataArray(
        [[True, True, True]], dims=("lat", "lon"), coords={"lat": [0.5], "lon": [-0.5, 3.0, 10.0]}
    )
    visible = buffered_ocean(result, ocean, 100)
    np.testing.assert_array_equal(visible, [[False, True, True]])
    assert bool(ocean.values.all())


def test_projected_buffer_keeps_high_latitude_ocean(tmp_path: Path) -> None:
    """
    Distinguishes projected metres from spherical distance and preserves geographic land.
    """

    coast = pinned(
        tmp_path / "polar-coast.geojson",
        {"type": "Polygon", "coordinates": [[[0, 60], [1, 60], [1, 61], [0, 61], [0, 60]]]},
    )
    ocean = xr.DataArray(
        [[True, True, False]], dims=("lat", "lon"), coords={"lat": [60.5], "lon": [2.0, 3.0, 4.0]}
    )
    result = coastal_ocean(ocean, 6371000, 150, coast)
    np.testing.assert_array_equal(result, [[False, True, False]])
    np.testing.assert_array_equal(ocean, [[True, True, False]])
    assert result.attrs["coastal_buffer_crs"] == "EPSG:3857"
    xr.testing.assert_equal(coastal_ocean(ocean, 6371000, 0, coast), ocean)


def test_coastal_exclusion_precedes_additional_trend_threshold() -> None:
    """
    Rejects near-coast cells and independent large-trend signals without changing geography.
    """

    ocean = xr.DataArray(
        [[False, True, True, True]],
        dims=("lat", "lon"),
        coords={"lat": [0.0], "lon": [0.0, 1.0, 4.0, 8.0]},
    )
    eligible = coastal_ocean(ocean, 6371000, 300)
    np.testing.assert_array_equal(eligible, [[False, False, True, True]])
    field = xr.full_like(ocean, 1.0, dtype=float).assign_attrs(units="mm yr-1")
    field.values[0, -1] = 15
    area = xr.ones_like(field).assign_attrs(units="m2")
    selection = select_ocean(field, ocean, area, 12, eligible)
    np.testing.assert_array_equal(selection.leakage_selection, [[False, False, True, False]])
    xr.testing.assert_identical(selection.ocean, ocean.rename("ocean"))


def test_buffered_pipeline_selections_and_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Uses the same coastal exclusion for both scientific selections and historical averaging.
    """

    spec, inputs, response, kernel = pipeline_case(monthly=False)
    eligible = inputs.ocean & (inputs.lon != inputs.lon.values[0])
    monkeypatch.setattr("load_models.ocean.coastal_ocean", lambda *unused_args: eligible)
    result = run_pipeline(spec, inputs, response, kernel)
    masks = result.stages[-1].diagnostics.masks
    xr.testing.assert_equal(masks.ocean_buffered, eligible)

    for name in ("degree_one_selection", "leakage_selection"):

        assert not bool((masks[name] & ~eligible).any())

    weights = inputs.cell_area_m2.where(eligible, 0)
    expected = (result.products.historical_trend * weights).sum() / weights.sum()
    assert result.products.historical_ocean_mean_trend.item() == pytest.approx(expected.item())


def test_compact_buffered_selections_and_figure_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Saves the scientific buffer and uses it for both selections and exported ocean series.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    eligible = inputs.ocean & (inputs.lon != inputs.lon.values[0])
    monkeypatch.setattr("load_models.ocean.coastal_ocean", lambda *unused_args: eligible)
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    xr.testing.assert_equal(result.payload.masks.ocean_buffered, eligible)

    for name in ("degree_one", "leakage"):

        assert not bool((result.payload.masks[name] & ~eligible).any())

    grid = result.payload.native_grid
    assert grid is not None
    weights = np.where(eligible, result.payload.masks.area, 0)
    expected = np.sum(grid.values * weights, axis=(1, 2)) / weights.sum()
    series = ocean_mean_series(result, result.payload)
    np.testing.assert_allclose(series["load"], expected, atol=1e-5, rtol=1e-5)


def assert_residual_recovery(result: CompactRunResult, kernel: xr.Dataset) -> None:
    """
    Compares recovered residual trends with the independently exported selected-point residuals.
    """

    residuals = residual_trends(result, kernel)
    selected = result.payload.masks.degree_one.values
    area = result.payload.masks.area.values
    assert (
        abs(np.sum(residuals.raw.values[selected] * area[selected]) / area[selected].sum()) < 1e-5
    )
    expected = compute_time_trend(result.payload.fields.residual, time_dim="date").trend
    np.testing.assert_allclose(
        residuals.raw.values.ravel()[np.flatnonzero(selected)],
        expected.values,
        atol=2e-5,
        rtol=2e-5,
    )


def assert_harmonic_patterns(result: CompactRunResult, trends: xr.Dataset) -> None:
    """
    Checks pure degree-one and (2,1) shapes against independent four-pi trigonometric formulas.
    """

    fields = result.payload.fields.sel(date=slice("2003-01-01", "2022-12-31"))
    increment = compute_time_trend(fields.degree_one - fields.reestimation, time_dim="date").trend
    latitude = np.deg2rad(trends.lat.values)[:, None]
    longitude = np.deg2rad(trends.lon.values)[None, :]
    expected = np.sqrt(3) * (
        increment.values[1, 0] * np.sin(latitude)
        + np.cos(latitude)
        * (increment.values[1, 1] * np.cos(longitude) + increment.values[0, 1] * np.sin(longitude))
    )
    np.testing.assert_allclose(trends.degree_one_increment, expected, atol=2e-5, rtol=2e-5)
    assert correction_audit(result)["degree_one_increment_21_mm"] == 0
    np.testing.assert_allclose(
        trends.degree_one - trends.reestimation, expected, atol=2e-5, rtol=2e-5
    )


def assert_pole_pattern(result: CompactRunResult, trends: xr.Dataset) -> None:
    """
    Validates C21/S21 subtraction before any ocean masking using an independent analytic pattern.
    """

    fields = result.payload.fields.sel(date=slice("2003-01-01", "2022-12-31")).copy(deep=True)
    elapsed = decimal_years(fields.date) - 2003
    fields.pole_tide.values[:, 2, 1] += 0.3 * elapsed
    fields.pole_tide.values[:, 0, 2] -= 0.2 * elapsed
    trends = map_trends(result, replace(result.payload, fields=fields))
    degree = xr.DataArray([2], dims="degree", coords={"degree": [2]})
    factor = (
        ewh_stokes_factor(result.reference.ewh_reference, degree)
        / ewh_stokes_factor(result.spec.scientific.inputs.input_ewh_reference, degree)
    ).item()
    increment = compute_time_trend(
        fields.pole_tide - fields.history * factor, time_dim="date"
    ).trend
    latitude = np.deg2rad(trends.lat.values)[:, None]
    longitude = np.deg2rad(trends.lon.values)[None, :]
    expected = (
        np.sqrt(15)
        * np.sin(latitude)
        * np.cos(latitude)
        * (increment.values[2, 1] * np.cos(longitude) + increment.values[0, 2] * np.sin(longitude))
    )
    assert float(np.max(np.abs(expected))) > 0.1
    np.testing.assert_allclose(trends.pole_pattern, expected, atol=2e-5, rtol=2e-5)
