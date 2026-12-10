"""
Composes pure reconstruction stages and fresh historical-normalization trials.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import overload

import numpy as np
import xarray as xr

from .compact import validate_compact
from .contracts import (
    BatchPolicy,
    CompactPayload,
    CompactReference,
    CompactRunResult,
    CompactRunSpec,
    CompactStage,
    LoadHistory,
    LoveNumberResponse,
    NormalizationReport,
    NormalizationStep,
    OceanMeanTrendResult,
    ResponseBatch,
    RunResult,
    RunSpec,
    SpectralBatch,
    StageDiagnostics,
    StageResult,
    TimeAxis,
    validate_normalization,
)
from .degree_one import invert_degree_one, invert_packed_degree_one
from .harmonics import select_ocean, synthesise_grid, synthesise_packed
from .histories import (
    PreparedHistory,
    build_history,
    corrected_trend,
    history_batches,
    history_statistics,
    prepare_history,
    prepare_pole_history,
    sample_observations,
)
from .intermediates import IntermediateWriter
from .leakage import correct_leakage, correct_packed_spectrum, to_time_domain
from .normalization import NormalizationFailure, next_denominator, stagnation_count
from .ocean import quadrature_inputs
from .ocean_trends import HistoricalTrendCollector, summarize_ocean_trends
from .packing import batch_slices
from .pole_preparation import IERS_POLE_MODEL, conventional_pole_tide
from .pole_tide import (
    prepare_pole_spectrum,
    replace_pole_batch,
    replace_pole_tide,
    spectral_response,
)
from .reestimation import reestimate_batch, reestimate_load
from .regular_harmonics import geometry_scope
from .responses import PreparedResponse, prepare_response
from .spectral import (
    OwnedSpectrum,
    forward_block,
    historical_trend,
    inverse_block,
    sample_block,
)
from .trends import decimal_years

__all__ = [
    "NormalizationFailure",
    "run_trial",
    "run_pipeline",
    "run_compact_pipeline",
    "CompactPipeline",
]


def trial_pole(inputs: xr.Dataset, history: LoadHistory | PreparedHistory) -> xr.Dataset:
    """
    Accepts exact-axis prepared anomalies or builds them from the covered C01 source.
    """

    pole = (
        inputs[["m1", "m2"]].copy(deep=True)
        if "m1" in inputs or "m2" in inputs
        else prepare_pole_history(
            inputs,
            history.axis if isinstance(history, PreparedHistory) else history.time_axis,
        )
    )

    if (
        "conventional_c21" not in inputs
        and "conventional_s21" not in inputs
        and inputs.attrs.get("conventional_pole_model") == IERS_POLE_MODEL
    ):

        return conventional_pole_tide(pole, str(inputs.attrs.get("correction_provenance", "")))

    for name in ("conventional_c21", "conventional_s21"):

        if name not in inputs or inputs[name].dims != ("time",):

            raise ValueError("Prepare the actual removed conventional correction on FFT time.")

        xr.align(pole, inputs[name], join="exact")
        pole[name] = inputs[name].copy(deep=True)

    pole.attrs.update(inputs.attrs)
    return pole


def trial_selection(
    stage: StageResult, axis: TimeAxis, grid: xr.Dataset, spec: RunSpec
) -> xr.Dataset:
    """
    Freezes a selection from this stage's corrected contemporary trend.
    """

    trend = corrected_trend(stage.coefficients, axis, historical=False)
    field = synthesise_grid(
        trend.expand_dims(time=[0.0]).assign_attrs(units="mm"),
        grid.lat,
        grid.lon,
        spec.convention,
    )
    field = field.isel(time=0, drop=True).assign_attrs(units="mm yr-1")
    return select_ocean(
        field,
        grid.ocean,
        grid.cell_area_m2,
        spec.settings.spatial.threshold_mm_per_year,
        grid.ocean_buffered,
    )


def compose_trial(
    spec: RunSpec,
    inputs: xr.Dataset,
    history: LoadHistory,
    response: LoveNumberResponse,
    kernel: xr.Dataset,
    selections: xr.Dataset | None = None,
) -> tuple[StageResult, ...]:
    """
    Runs the ordered stages once, computing each scientific mask at its declared boundary.
    """

    if kernel.attrs.get("level") != (
        7 if inputs.attrs.get("contemporary_product") == "filled_mssa" else 5
    ):

        raise ValueError("DDK level must be 7 for filled M-SSA and 5 for DDK5 observations.")

    grid = quadrature_inputs(inputs, spec)
    initial = StageResult(
        "history",
        history.coefficients,
        StageDiagnostics(
            xr.Dataset(attrs={"normalization_denominator": history.normalization}),
            xr.Dataset(),
            xr.Dataset(),
        ),
        spec.convention,
        spec.inputs.input_ewh_reference,
        history.provenance,
    )
    pole = replace_pole_tide(history, trial_pole(inputs, history), response, spec)
    estimated = reestimate_load(pole, response, spec)
    selection = (
        trial_selection(
            to_time_domain(estimated, history.time_axis), history.time_axis, grid, spec
        ).rename(leakage_selection="degree_one_selection")
        if selections is None
        else selections[["ocean", "cell_area_m2", "degree_one_selection"]]
    )
    degree_one = invert_degree_one(estimated, response, selection, spec)
    temporal = to_time_domain(degree_one, history.time_axis)
    selection = (
        trial_selection(temporal, history.time_axis, grid, spec)
        if selections is None
        else selections[["ocean", "cell_area_m2", "leakage_selection"]]
    )
    selection.leakage_selection.attrs["computed_from"] = "post-degree-one contemporary trend"
    load_potential = spectral_response(
        response.values.sel(boundary="load", component="k", drop=True),
        degree_one.coefficients,
    )
    leakage = to_time_domain(
        correct_leakage(degree_one, selection, kernel, load_potential),
        history.time_axis,
    )
    leakage.diagnostics.masks["ocean_buffered"] = grid.ocean_buffered
    return initial, pole, estimated, degree_one, leakage


@geometry_scope()
def run_trial(
    spec: RunSpec,
    inputs: xr.Dataset,
    response: LoveNumberResponse,
    kernel: xr.Dataset,
    denominator: float,
) -> tuple[StageResult, ...]:
    """
    Rebuilds a complete trial from original inputs without compounding prior corrections.
    """

    history = build_history(spec, inputs, denominator)
    return compose_trial(spec, inputs, history, response, kernel)


def trend_products(stage: StageResult, history: LoadHistory) -> xr.Dataset:
    """
    Returns corrected trends and a geographic ocean mean, using bounded quadrature storage.
    """

    masks = stage.diagnostics.masks
    fields = {}

    for name, historical in (("historical_trend", True), ("contemporary_trend", False)):

        trend = corrected_trend(stage.coefficients, history.time_axis, historical)
        field = synthesise_grid(
            trend.expand_dims(time=[0.0]).assign_attrs(units="mm"),
            masks.lat,
            masks.lon,
            stage.convention,
        ).isel(time=0, drop=True)
        fields[name] = field.assign_attrs(units="mm yr-1")

    products = xr.Dataset(fields)
    area = masks.cell_area_m2.where(masks.ocean_buffered, 0)

    if float(area.sum()) <= 0:

        raise ValueError("Historical normalization requires a nonempty geographic ocean.")

    products["historical_ocean_mean_trend"] = (products.historical_trend * area).sum() / area.sum()
    products.historical_ocean_mean_trend.attrs["units"] = "mm yr-1"
    products.attrs["historical_window"] = "[1900-01-01, 2003-01-01); uniform physical samples"
    products.attrs["contemporary_window"] = (
        "[2003-01-01, 2023-01-01); original dates when available"
    )
    return products


def final_products(
    products: xr.Dataset, history: LoadHistory, stage: StageResult, spec: RunSpec
) -> xr.Dataset:
    """
    Retains original constraints and exposes corrected M-SSA on original contemporary epochs.
    """

    constraints = history.constraints
    products["original_contemporary_trend"] = constraints.contemporary_trend
    products["original_observation_coefficients"] = constraints.observation_coefficients
    products["interpolated"] = constraints.interpolation_flags
    products["join_offsets"] = constraints.join_offsets

    if spec.mode == "monthly":

        sampled = sample_observations(stage.coefficients, history.time_axis)
        dates = sampled.observation.values
        retained = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))
        monthly = sampled.isel(observation=np.flatnonzero(retained)).rename(
            observation="monthly_date"
        )
        masks = stage.diagnostics.masks
        products["monthly_coefficients"] = monthly
        products["monthly_ewh"] = synthesise_grid(
            monthly.rename(monthly_date="time"), masks.lat, masks.lon, spec.convention
        ).rename(time="monthly_date")
        products["monthly_interpolated"] = constraints.interpolation_flags.isel(
            observation=np.flatnonzero(retained)
        ).rename(observation="monthly_date")

    products.attrs["observation_operator_limit"] = (
        "DDK7 approximates M-SSA; no lobe-edge or data-dependent response"
        if spec.mode == "monthly" or stage.diagnostics.values.attrs["ddk_level"] == 7
        else "DDK5 forward leakage operator"
    )
    return products


def normalization_report(
    history: LoadHistory,
    stages: tuple[StageResult, ...],
    products: xr.Dataset,
    steps: tuple[NormalizationStep, ...],
) -> NormalizationReport:
    """
    Appends the processed trend and the two trial-specific mask identities.
    """

    trend = float(products.historical_ocean_mean_trend)
    target = history.constraints.target_historical_trend_mm_per_year
    masks = stages[-1].diagnostics.masks
    step = NormalizationStep(
        len(steps) + 1,
        history.normalization,
        trend,
        trend - target,
        masks.degree_one_selection.attrs["sha256"],
        masks.leakage_selection.attrs["sha256"],
    )
    return NormalizationReport(target, (*steps, step), False, "trial_limit")


@geometry_scope()
def run_pipeline(
    spec: RunSpec, inputs: xr.Dataset, response: LoveNumberResponse, kernel: xr.Dataset
) -> RunResult:
    """
    Returns fresh trial products with explicit convergence status; invalid normalization fails.
    """

    validate_normalization(spec)
    denominator = spec.settings.initial_normalization
    report = NormalizationReport(float("nan"), (), False, "trial_limit")
    stagnant = 0
    selections = None

    for _ in range(spec.settings.normalization.max_trials):

        history = build_history(spec, inputs, denominator)

        if (
            not np.isfinite(history.constraints.target_historical_trend_mm_per_year)
            or history.constraints.target_historical_trend_mm_per_year == 0
        ):

            raise NormalizationFailure(
                replace(
                    report,
                    target_mm_per_year=history.constraints.target_historical_trend_mm_per_year,
                    reason="invalid_ratio",
                )
            )

        stages = compose_trial(spec, inputs, history, response, kernel, selections)

        if selections is None:

            selections = stages[-1].diagnostics.masks.copy(deep=True)

        products = trend_products(stages[-1], history)
        report = normalization_report(history, stages, products, report.steps)

        converged = (
            abs(report.steps[-1].residual_mm_per_year)
            <= spec.settings.normalization.tolerance_mm_per_year
        )

        if converged or len(report.steps) == spec.settings.normalization.max_trials:

            if not converged:

                next_denominator(report)

            return RunResult(
                spec,
                history.time_axis,
                stages,
                replace(
                    report,
                    converged=converged,
                    reason="converged" if converged else "trial_limit",
                ),
                final_products(products, history, stages[-1], spec),
            )

        denominator = next_denominator(report)
        stagnant = stagnation_count(report, stagnant)

        if stagnant >= spec.settings.normalization.stagnation_trials:

            raise NormalizationFailure(replace(report, reason="stagnation"))

    raise NormalizationFailure(report)


@dataclass
class CompactPipeline:
    """
    Borrows immutable prepared inputs and owns only one complete packed trial spectrum.
    """

    prepared: PreparedHistory
    source: PreparedResponse
    kernel: xr.Dataset
    grid: xr.Dataset
    pole: xr.Dataset
    batches: BatchPolicy
    intermediates: IntermediateWriter | HistoricalTrendCollector | None = None

    @property
    def spec(self) -> RunSpec:
        """
        Returns the frozen scientific selection.
        """

        return self.prepared.spec

    def retain_historical(self, name: str, slopes: np.ndarray, saved: np.ndarray) -> None:
        """
        Retains only harmonic slope vectors for the current normalization trial when requested.
        """

        if isinstance(self.intermediates, HistoricalTrendCollector):

            self.intermediates.retain(name, slopes, saved)

    @property
    def historical_trends(self) -> dict[str, np.ndarray] | None:
        """
        Borrows the current trial's small slope vectors only for summary exports.
        """

        return (
            self.intermediates.trends
            if isinstance(self.intermediates, HistoricalTrendCollector)
            else None
        )

    def response_at(self, frequencies: np.ndarray) -> ResponseBatch:
        """
        Borrows prepared complex64 responses without repeating interpolation.
        """

        return self.source.batch(frequencies)

    def sample_spectrum(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Reduces full-record harmonic blocks to saved dates and historical slopes.
        """

        prepared = self.prepared
        saved = np.empty((len(prepared.sampling.dates), values.shape[1]), np.float32)
        slopes = np.empty(values.shape[1], np.float64)

        for block in batch_slices(values.shape[1], self.batches.harmonic_width):

            temporal = inverse_block(
                values[:, block], prepared.geometry, self.batches.harmonic_width
            )
            saved[:, block] = sample_block(temporal, prepared.sampling, prepared.geometry)
            slopes[block] = history_statistics(prepared, temporal)
            del temporal

        return saved, slopes

    def field(self, values: np.ndarray, dates: np.ndarray | None = None) -> xr.DataArray:
        """
        Labels one unique saved packed field without copying its scientific buffer.
        """

        dates = self.prepared.sampling.dates if dates is None else dates
        side = self.spec.settings.spatial.harmonic_limit + 1
        return xr.DataArray(
            values.reshape(len(dates), side, side),
            dims=("date", "packed_row", "packed_col"),
            coords={
                "date": dates,
                "packed_row": np.arange(side),
                "packed_col": np.arange(side),
            },
            attrs={"units": "mm"},
        )

    def selection(self, saved: np.ndarray) -> xr.Dataset:
        """
        Freezes a native-grid ocean selection from the trial's contemporary Gregorian trend.
        """

        dates = xr.DataArray(self.prepared.sampling.dates, dims="date")
        years = decimal_years(dates).values
        slope = historical_trend(saved, years).astype(np.float32)
        field = synthesise_packed(
            slope[None], self.grid.lat, self.grid.lon, self.spec.convention, 1
        )[0]
        trend = xr.DataArray(
            field,
            dims=("lat", "lon"),
            coords={"lat": self.grid.lat, "lon": self.grid.lon},
            attrs={"units": "mm yr-1"},
        )
        return select_ocean(
            trend,
            self.grid.ocean,
            self.grid.cell_area_m2,
            self.spec.settings.spatial.threshold_mm_per_year,
            self.grid.ocean_buffered,
        )

    def initial_spectrum(self, denominator: float) -> OwnedSpectrum:
        """
        Builds a fresh packed positive spectrum directly from bounded history batches.
        """

        workspace = OwnedSpectrum.allocate(
            self.prepared.geometry, self.spec.settings.spatial.harmonic_limit
        )
        values = workspace.take()

        for batch in history_batches(self.prepared, denominator, self.batches.harmonic_width):

            values[:, batch.start : batch.stop] = forward_block(
                batch.values, self.prepared.geometry, self.batches.harmonic_width
            )
            del batch

        return OwnedSpectrum(values)

    def replace_and_reestimate(self, values: np.ndarray, fields: xr.Dataset) -> None:
        """
        Applies pole replacement then exactly one load ratio, retiring each owned block.
        """

        pole_saved = np.empty(
            (
                (len(self.prepared.sampling.dates), values.shape[1])
                if self.historical_trends is None
                else (0, 0)
            ),
            np.float32,
        )

        for block in batch_slices(len(values), self.batches.frequency_width):

            positive = self.prepared.geometry.frequencies[max(block.start, 1) : block.stop]
            response = self.response_at(positive) if len(positive) else None
            borrowed = SpectralBatch(block.start, block.stop, 0, values.shape[1], values[block])
            replaced = replace_pole_batch(
                borrowed, self.pole, response, self.prepared.geometry, self.spec
            )
            values[block] = replaced.values
            del borrowed, replaced, response

        for block in batch_slices(values.shape[1], self.batches.harmonic_width):

            temporal = inverse_block(
                values[:, block], self.prepared.geometry, self.batches.harmonic_width
            )

            if self.historical_trends is None:

                pole_saved[:, block] = sample_block(
                    temporal, self.prepared.sampling, self.prepared.geometry
                )

            if isinstance(self.intermediates, HistoricalTrendCollector):

                self.intermediates("pole_tide", block, temporal)
            del temporal

        if self.historical_trends is None:

            fields["pole_tide"] = self.field(pole_saved)

        for block in batch_slices(len(values), self.batches.frequency_width):

            positive = self.prepared.geometry.frequencies[max(block.start, 1) : block.stop]
            response = self.response_at(positive) if len(positive) else None
            borrowed = SpectralBatch(block.start, block.stop, 0, values.shape[1], values[block])
            corrected = reestimate_batch(borrowed, response, self.prepared.geometry, self.spec)
            values[block] = corrected.values
            del borrowed, corrected, response

    def trial(
        self, denominator: float, selections: xr.Dataset | None = None
    ) -> tuple[CompactPayload, float]:
        """
        Retires each stage after saved fields/statistics, returning no extended work buffers.
        """

        if self.historical_trends is not None:

            self.historical_trends.clear()
        values = self.initial_spectrum(denominator).take()
        saved, slopes = self.sample_spectrum(values)
        self.retain_historical("history", slopes, saved)
        fields = (
            xr.Dataset({"history": self.field(saved)})
            if self.historical_trends is None
            else xr.Dataset()
        )
        self.replace_and_reestimate(values, fields)
        saved, slopes = self.sample_spectrum(values)
        self.retain_historical("reestimation", slopes, saved)

        if self.historical_trends is None:

            fields["reestimation"] = self.field(saved)
        degree_selection = (
            self.selection(saved).rename(leakage_selection="degree_one_selection")
            if selections is None
            else selections[["ocean", "cell_area_m2", "degree_one_selection"]]
        )
        ocean = invert_packed_degree_one(
            OwnedSpectrum(values),
            self.response_at,
            degree_selection,
            self.spec,
            self.prepared.geometry,
            self.prepared.sampling,
            self.batches,
            (
                self.intermediates
                if isinstance(self.intermediates, HistoricalTrendCollector)
                else None
            ),
        )
        del values

        if self.historical_trends is None:

            fields["degree_one"] = ocean.fields["load"]
            fields.update(ocean.fields[["geoid", "obd", "residual"]])
        saved = ocean.fields["load"].values.reshape(len(self.prepared.sampling.dates), -1)
        leakage_selection = (
            self.selection(saved)
            if selections is None
            else selections[["ocean", "cell_area_m2", "leakage_selection"]]
        )
        corrected = correct_packed_spectrum(
            ocean.spectrum,
            leakage_selection,
            self.kernel,
            self.spec.inputs.selected_ewh_reference,
            self.spec.convention,
            self.batches,
            self.spec.settings.spatial.conditioning_relative_error_budget,
            response_at=self.response_at,
            geometry=self.prepared.geometry,
        )
        values = corrected.take()
        saved, slopes = self.sample_spectrum(values)
        del values

        if self.historical_trends is None:

            fields["leakage"] = self.field(saved)
        self.retain_historical("leakage", slopes, saved)
        measured = self.historical_mean(slopes)
        return (
            self.payload(
                fields,
                degree_selection,
                leakage_selection,
                ocean.diagnostics,
                denominator,
            ),
            measured,
        )

    def historical_mean(self, slopes: np.ndarray) -> float:
        """
        Integrates full-record historical slopes over the fixed geographic ocean.
        """

        trend = synthesise_packed(
            slopes.astype(np.float32)[None],
            self.grid.lat,
            self.grid.lon,
            self.spec.convention,
            1,
        )[0]
        area = np.where(self.grid.ocean_buffered.values, self.grid.cell_area_m2.values, 0)

        if area.sum() <= 0:

            raise ValueError("Historical normalization requires a nonempty geographic ocean.")

        return float(np.sum(trend * area, dtype=np.float64) / area.sum())

    def payload(
        self,
        fields: xr.Dataset,
        degree_selection: xr.Dataset,
        leakage_selection: xr.Dataset,
        diagnostics: xr.Dataset,
        denominator: float,
    ) -> CompactPayload:
        """
        Collects shared masks and compact fields without retaining the ocean workspace.
        """

        masks = xr.Dataset(
            {
                "ocean": self.grid.ocean,
                "ocean_buffered": self.grid.ocean_buffered,
                "area": self.grid.cell_area_m2,
                "degree_one": degree_selection.degree_one_selection,
                "leakage": leakage_selection.leakage_selection,
            }
        )
        diagnostics.attrs.update(
            load_ratio_applications=1,
            input_degree_one_policy="retain_until_replacement",
            leakage_iterations=1,
            ddk_conversion="selected frequency-dependent",
            ddk_dc_policy="spectral DC unchanged",
        )
        stages = tuple(
            CompactStage(
                name,
                name,
                (
                    ("degree_one",)
                    if name == "degree_one"
                    else (("leakage",) if name == "leakage" else ())
                ),
                ("rank", "condition") if name == "degree_one" else (),
            )
            for name in (
                "history",
                "pole_tide",
                "reestimation",
                "degree_one",
                "leakage",
            )
        )
        observations, constraints = (
            self.constraints(denominator)
            if self.historical_trends is None
            else (xr.Dataset(), xr.Dataset())
        )
        return CompactPayload(
            stages=stages,
            fields=fields,
            observations=observations,
            masks=masks,
            diagnostics=diagnostics,
            constraints=constraints,
            native_grid=(
                self.native_grid(fields.leakage) if self.historical_trends is None else None
            ),
        )

    def native_grid(self, field: xr.DataArray) -> xr.DataArray:
        """
        Synthesizes the final saved EWH map in bounded date blocks on the original grid.
        """

        grid = np.empty((len(field.date), len(self.grid.lat), len(self.grid.lon)), np.float32)

        for block in batch_slices(len(grid), self.batches.time_width):

            grid[block] = synthesise_packed(
                field.values[block].reshape(block.stop - block.start, -1),
                self.grid.lat,
                self.grid.lon,
                self.spec.convention,
                self.batches.time_width,
            )

        return xr.DataArray(
            grid,
            dims=("date", "lat", "lon"),
            coords={"date": field.date, "lat": self.grid.lat, "lon": self.grid.lon},
            attrs={"units": "mm"},
        )

    def constraints(self, denominator: float) -> tuple[xr.Dataset, xr.Dataset]:
        """
        Retains original observations, flags, trend and trial join offsets once.
        """

        dates = self.prepared.axis.coordinates.observation.values
        retained = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))
        observations = xr.Dataset(
            {
                "original": self.field(self.prepared.observations[retained], dates[retained]),
                "interpolated": (
                    "date",
                    self.prepared.flags.values[retained].astype(bool),
                ),
            }
        )
        constraints = xr.Dataset()

        for name, values, units in (
            ("contemporary_trend", self.prepared.trend, "mm/year"),
            ("join_offsets", self.prepared.join_offsets(denominator), "mm"),
        ):

            side = self.spec.settings.spatial.harmonic_limit + 1
            constraints[name] = xr.DataArray(
                values.reshape(side, side),
                dims=("packed_row", "packed_col"),
                coords={"packed_row": np.arange(side), "packed_col": np.arange(side)},
                attrs={"units": units},
            )

        return observations, constraints


@overload
def run_compact_pipeline(
    spec: RunSpec,
    inputs: xr.Dataset,
    source: xr.Dataset | PreparedResponse,
    kernel: xr.Dataset,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    historical_trends: None = None,
) -> CompactRunResult: ...


@overload
def run_compact_pipeline(
    spec: RunSpec,
    inputs: xr.Dataset,
    source: xr.Dataset | PreparedResponse,
    kernel: xr.Dataset,
    batches: BatchPolicy,
    intermediates: Path | None,
    historical_trends: dict[str, np.ndarray],
) -> OceanMeanTrendResult: ...


@geometry_scope()
def run_compact_pipeline(
    spec: RunSpec,
    inputs: xr.Dataset,
    source: xr.Dataset | PreparedResponse,
    kernel: xr.Dataset,
    batches: BatchPolicy = BatchPolicy(),
    intermediates: Path | None = None,
    historical_trends: dict[str, np.ndarray] | None = None,
) -> CompactRunResult | OceanMeanTrendResult:
    """
    Runs the general compact pipeline with fresh normalization trials and bounded stage consumers.
    """

    validate_normalization(spec)
    expected = 7 if inputs.attrs.get("contemporary_product") == "filled_mssa" else 5

    if kernel.attrs.get("level") != expected:

        raise ValueError("DDK level must be 7 for filled M-SSA and 5 for DDK5 observations.")

    prepared = prepare_history(spec, inputs)
    response = (
        source
        if isinstance(source, PreparedResponse)
        else prepare_response(
            source,
            spec.inputs.response,
            prepared.geometry,
            spec.settings.spatial.harmonic_limit,
            batches.frequency_width,
        )
    )
    response.validate_grid(
        spec.inputs.response, prepared.geometry, spec.settings.spatial.harmonic_limit
    )
    pole = compact_trial_pole(inputs, prepared)
    runner = CompactPipeline(
        prepared,
        response,
        kernel,
        quadrature_inputs(inputs, spec),
        prepare_pole_spectrum(pole, prepared.geometry, spec),
        batches,
        (
            HistoricalTrendCollector(prepared, historical_trends)
            if historical_trends is not None
            else (
                IntermediateWriter(intermediates, prepared, response, batches)
                if intermediates is not None
                else None
            )
        ),
    )
    return normalize_compact(runner)


def normalize_compact(
    runner: CompactPipeline,
) -> CompactRunResult | OceanMeanTrendResult:
    """
    Retains scalar trial reports while releasing each rejected compact payload before rebuilding.
    """

    spec = runner.spec
    batches = runner.batches
    report = NormalizationReport(
        runner.prepared.scaling.target_historical_trend_mm_per_year,
        (),
        False,
        "trial_limit",
    )

    if not np.isfinite(report.target_mm_per_year) or report.target_mm_per_year == 0:

        raise NormalizationFailure(replace(report, reason="invalid_ratio"))

    denominator = spec.settings.initial_normalization
    stagnant = 0
    selections = None

    for _ in range(spec.settings.normalization.max_trials):

        if isinstance(runner.intermediates, IntermediateWriter):

            runner.intermediates.write_trial(len(report.steps) + 1, denominator)

        payload, measured = runner.trial(denominator, selections)

        if selections is None:

            selections = payload.masks.rename(
                area="cell_area_m2",
                degree_one="degree_one_selection",
                leakage="leakage_selection",
            ).copy(deep=True)

        trial = len(report.steps) + 1

        for name, stage in (("degree_one", "reestimation"), ("leakage", "degree_one")):

            if (
                payload.masks[name].attrs.get("threshold_mm_per_year")
                != spec.settings.spatial.threshold_mm_per_year
            ):

                raise ValueError("Trial mask threshold differs from the configured hyperparameter.")

            payload.masks[name].attrs.update(trial=1, producing_stage=stage)

        step = NormalizationStep(
            trial,
            denominator,
            measured,
            measured - report.target_mm_per_year,
            payload.masks.degree_one.attrs["sha256"],
            payload.masks.leakage.attrs["sha256"],
        )
        report = replace(report, steps=(*report.steps, step))

        converged = (
            abs(step.residual_mm_per_year) <= spec.settings.normalization.tolerance_mm_per_year
        )

        if converged or trial == spec.settings.normalization.max_trials:

            if not converged:

                next_denominator(report)

            if runner.historical_trends is not None:

                return summarize_ocean_trends(
                    spec,
                    replace(
                        report,
                        converged=converged,
                        reason="converged" if converged else "trial_limit",
                    ),
                    payload,
                    runner.historical_trends,
                )

            result = CompactRunResult(
                CompactRunSpec(spec),
                runner.prepared.geometry,
                runner.prepared.sampling,
                batches,
                CompactReference(
                    spec.convention,
                    spec.inputs.selected_ewh_reference,
                    spec.inputs.sources,
                ),
                payload,
                replace(
                    report,
                    converged=converged,
                    reason="converged" if converged else "trial_limit",
                ),
            )
            validate_compact(result)
            return result

        del payload

        denominator = next_denominator(report)
        stagnant = stagnation_count(report, stagnant, float(np.spacing(np.float32(1))))

        if stagnant >= spec.settings.normalization.stagnation_trials:

            raise NormalizationFailure(replace(report, reason="stagnation"))

    raise NormalizationFailure(report)


compact_trial_pole = trial_pole
