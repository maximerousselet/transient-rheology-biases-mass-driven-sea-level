"""
Assembles immutable trend/monthly histories and symmetric physical-time extensions.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import xarray as xr

from symbolic_base_models.signal import make_antisymmetric

from .compact import geometry_from_axis, sampling_from_axis, validate_history_batch
from .contracts import (
    HistoryBatch,
    HistoryConstraints,
    LoadHistory,
    RunSpec,
    TimeAxis,
    validate_harmonics,
)
from .harmonics import analyse_grid, cell_areas
from .history_time import (
    ORIGIN,
    SECONDS_PER_YEAR,
    build_time_axis,
    date_seconds,
    year_seconds,
)
from .packing import batch_slices, mode_indices
from .pole_preparation import extend_c01
from .spectral import FourierGeometry, SamplingPlan, historical_trend
from .trends import compute_time_trend, decimal_years

__all__ = [
    "build_history",
    "corrected_trend",
    "sample_observations",
    "PreparedHistory",
    "HistoricalScaling",
    "prepare_scaling",
    "history_column",
    "history_statistics",
    "prepare_history",
    "history_batches",
    "prepare_pole_history",
    "extend_series",
    "historical_scalar",
    "contemporary_constraints",
    "contemporary_series",
    "forward_history",
    "pole_anomalies",
    "project_contemporary",
    "record_history_diagnostics",
    "fit_contemporary_trend",
]


def extend_series(values: np.ndarray, bridge_intervals: int) -> np.ndarray:
    """
    Extends along axis zero using the shared cubic bridge and exact antisymmetric reversal.
    """

    if bridge_intervals < 2 or bridge_intervals % 2 or not np.isfinite(values).all():

        raise ValueError("Require finite samples and a positive even bridge interval count.")

    flattened = values.reshape(values.shape[0], -1)
    result = np.empty((2 * len(values) + bridge_intervals - 1, flattened.shape[1]), dtype=float)

    for index in range(flattened.shape[1]):

        result[:, index] = make_antisymmetric(flattened[:, index], bridge_intervals)

    centre = len(result) // 2
    result[centre] = 0
    result[centre + 1 :] = -result[:centre][::-1]
    return result.reshape((len(result), *values.shape[1:]))


def historical_scalar(
    spec: RunSpec, inputs: xr.Dataset, seconds: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Returns the zero-baseline/LIA scalar and the fitted 2003–2018 source slope in mm/year.
    """

    years = np.asarray(inputs.year.values, dtype=float)
    history = np.asarray(inputs.history_mm.values, dtype=float)

    if (
        not np.array_equal(years, np.arange(1900, 2019))
        or not np.isfinite(history).all()
        or inputs.history_mm.attrs.get("units") != "mm"
    ):

        raise ValueError("History requires finite annual mm values from 1900 through 2018.")

    selected = years >= 2003
    slope = float(np.polyfit(years[selected] - 2003, history[selected], 1)[0])

    if not np.isfinite(slope) or slope == 0:

        raise ValueError("Contemporary historical slope must be finite and nonzero.")

    # Annual continuation nodes preserve the fitted decimal-year slope through 2023 exactly.
    extended_years = np.arange(1900, 2024, dtype=float)
    extended_history = np.append(
        history - history[0], history[-1] - history[0] + slope * np.arange(1, 6)
    )
    scalar = np.interp(seconds, year_seconds(extended_years), extended_history, left=0)
    policy = spec.settings.history

    if policy.lia_start_year is None or policy.lia_end_year is None:

        if (
            policy.lia_start_year is not None
            or policy.lia_end_year is not None
            or policy.lia_amplitude_mm != 0
        ):

            raise ValueError("Disabled LIA requires both dates absent and zero amplitude.")

    else:

        if not (
            spec.settings.time.plateau_start_year
            <= policy.lia_start_year
            < policy.lia_end_year
            <= 1900
        ) or not np.isfinite(policy.lia_amplitude_mm):

            raise ValueError("LIA requires ordered pre-1900 dates inside the physical history.")

        start, end = year_seconds(np.array([policy.lia_start_year, policy.lia_end_year]))
        scalar += policy.lia_amplitude_mm * np.clip((seconds - start) / (end - start), 0, 1)

    return scalar, slope


def project_contemporary(spec: RunSpec, inputs: xr.Dataset) -> xr.DataArray:
    """
    Accepts explicit coefficients or projects the native grid through Agent 4's public boundary.
    """

    if "contemporary_coefficients" in inputs:

        return inputs.contemporary_coefficients

    field = inputs.contemporary_ewh.rename(observation="time").copy(deep=True)
    field.attrs["conditioning_relative_error_budget"] = (
        spec.settings.spatial.conditioning_relative_error_budget
    )
    areas = cell_areas(field.lat, field.lon, spec.inputs.input_ewh_reference.earth_radius_m)
    return analyse_grid(field, areas, spec.settings.spatial.harmonic_limit, spec.convention).rename(
        time="observation"
    )


def contemporary_constraints(
    spec: RunSpec, inputs: xr.Dataset
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Validates the explicit projected-harmonic boundary and freezes the selected Gregorian fit.
    """

    coefficients = (
        project_contemporary(spec, inputs)
        .transpose("observation", "cs", "degree", "order")
        .copy(deep=True)
    )
    validate_harmonics(coefficients.rename(observation="time"), "time")

    if coefficients.sizes["degree"] != spec.settings.spatial.harmonic_limit + 1:

        raise ValueError("Projected harmonic limit differs from RunSpec.")

    dates = np.asarray(coefficients.observation.values, dtype="datetime64[s]")
    date_seconds(coefficients.observation.values)
    selected = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))

    if len(dates) and (selected.sum() < 2 or not np.all(np.diff(dates) > np.timedelta64(0, "s"))):

        raise ValueError(
            "Require unique increasing contemporary dates and at least two selected epochs."
        )

    flags = inputs.interpolated.copy(deep=True)

    if flags.dims != ("observation",) or flags.dtype != np.dtype(bool):

        raise ValueError("Interpolation flags must be Boolean on observation dates.")

    if spec.mode == "monthly":

        if inputs.attrs.get("contemporary_product") != "filled_mssa":

            raise ValueError("Monthly mode requires explicitly declared filled_mssa input.")

        months = dates[selected].astype("datetime64[M]")
        expected = np.arange(
            np.datetime64("2003-01"), np.datetime64("2023-01"), dtype="datetime64[M]"
        )

        if not np.array_equal(months, expected):

            raise ValueError("Monthly mode requires exactly one epoch per month in 2003–2022.")

        if dates[0] > np.datetime64("2003-01-01") or dates[-1] < np.datetime64("2003-01-01"):

            raise ValueError("Monthly input must bracket the 2003-01-01 join.")

    if spec.convention.mass_convention == "zero":

        coefficients.loc[{"cs": "C", "degree": 0, "order": 0}] = 0

    trend = fit_contemporary_trend(spec, inputs, coefficients, selected)
    return coefficients, flags, trend


def fit_contemporary_trend(
    spec: RunSpec, inputs: xr.Dataset, coefficients: xr.DataArray, selected: np.ndarray
) -> xr.DataArray:
    """
    Fits actual observations or validates an explicit trend-only synthetic fixture.
    """

    if coefficients.sizes["observation"]:

        return compute_time_trend(coefficients.isel(observation=selected), "observation").trend

    if spec.mode != "trend" or "contemporary_trend" not in inputs:

        raise ValueError("Empty observations require an explicit synthetic contemporary trend.")

    trend = inputs.contemporary_trend.copy(deep=True)

    if trend.dims != ("cs", "degree", "order") or trend.attrs.get("units") != "mm yr-1":

        raise ValueError("Synthetic contemporary trend requires cs/degree/order and mm yr-1.")

    check = trend.expand_dims(time=[0.0]).assign_attrs(units="mm")
    validate_harmonics(check, "time")

    if spec.convention.mass_convention == "zero":

        trend.loc[{"cs": "C", "degree": 0, "order": 0}] = 0

    return trend


def contemporary_series(
    spec: RunSpec,
    observations: xr.DataArray,
    seconds: np.ndarray,
    join: float,
    trend: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resamples monthly values or constructs a trend continuation before the join offset.
    """

    if spec.mode == "trend":

        dates = np.datetime64(ORIGIN, "s") + np.maximum(seconds, join).astype("timedelta64[s]")
        elapsed = decimal_years(xr.DataArray(dates, dims="time")).values - 2003
        return elapsed[:, None, None, None] * trend.values, np.zeros_like(trend.values)

    flat = observations.values.reshape(len(observations), -1)
    source_seconds = date_seconds(observations.observation.values)
    contemporary = np.stack(
        [np.interp(seconds, source_seconds, column) for column in flat.T], axis=1
    ).reshape((len(seconds), *trend.shape))
    join_value = np.array([np.interp(join, source_seconds, column) for column in flat.T]).reshape(
        trend.shape
    )
    return contemporary, join_value


def forward_history(
    spec: RunSpec,
    inputs: xr.Dataset,
    observations: xr.DataArray,
    trend: xr.DataArray,
    time_axis: TimeAxis,
    denominator: float,
) -> tuple[np.ndarray, xr.DataArray]:
    """
    Scales historical coefficients and joins contemporaries by constant harmonic offsets.
    """

    coordinates = time_axis.coordinates
    seconds = coordinates.time.values[: int(coordinates.attrs["physical_forward_count"])]
    join = float(date_seconds(np.array(["2003-01-01"], dtype="datetime64[s]"))[0])
    scalar, source_slope = historical_scalar(spec, inputs, np.append(seconds, join))
    values = scalar[:-1, None, None, None] * trend.values / (source_slope * denominator)
    contemporary, join_value = contemporary_series(spec, observations, seconds, join, trend)
    offset = scalar[-1] * trend.values / (source_slope * denominator) - join_value
    contemporary += offset
    values[seconds >= join] = contemporary[seconds >= join]
    values[seconds < float(coordinates.attrs["plateau_start_seconds"])] = 0
    return values, xr.DataArray(
        offset,
        dims=trend.dims,
        coords=trend.coords,
        attrs={
            "units": "mm",
            "applied_to": "contemporary branch; constant per harmonic",
        },
    )


def build_history(spec: RunSpec, inputs: xr.Dataset, denominator: float) -> LoadHistory:
    """
    Builds a fresh uniform harmonic trial; historical scaling leaves contemporary constraints fixed.
    """

    if not np.isfinite(denominator) or denominator <= 0:

        raise ValueError("Historical normalization denominator must be finite and positive.")

    observations, flags, trend = contemporary_constraints(spec, inputs)
    axis = build_time_axis(spec.settings.time, observations.observation)
    values, offsets = forward_history(spec, inputs, observations, trend, axis, denominator)
    coordinates = axis.coordinates
    extended = extend_series(values, int(coordinates.attrs["bridge_intervals"]))
    coefficients = xr.DataArray(
        extended,
        dims=("time", "cs", "degree", "order"),
        coords={
            "time": coordinates.time,
            "cs": observations.cs,
            "degree": observations.degree,
            "order": observations.order,
        },
        attrs={
            "units": "mm",
            "domain": "time",
            "extension": "antisymmetric cubic Hermite; no independent demeaning",
        },
    )
    validate_harmonics(coefficients, "time")
    record_history_diagnostics(axis, coefficients, observations, offsets)
    years = np.asarray(inputs.year.values, dtype=float)
    target = float(
        np.polyfit(years[years < 2003] - 1900, inputs.history_mm.values[years < 2003], 1)[0]
    )
    constraints = HistoryConstraints(trend.copy(deep=True), observations, flags, offsets, target)
    return LoadHistory(
        coefficients,
        constraints,
        axis,
        spec.convention,
        denominator,
        spec.inputs.sources,
    )


def record_history_diagnostics(
    axis: TimeAxis,
    coefficients: xr.DataArray,
    observations: xr.DataArray,
    offsets: xr.DataArray,
) -> None:
    """
    Records extension roundoff and observation interpolation error without altering constraints.
    """

    coordinates = axis.coordinates
    values = coefficients.values
    coordinates.attrs["estimated_complex_spectrum_bytes"] = values.size * 16
    coordinates.attrs["outer_boundary_residual_mm"] = float(np.max(np.abs(values[0] - values[-1])))
    coordinates.attrs["antisymmetry_residual_mm"] = float(np.max(np.abs(values + values[::-1])))
    coordinates.attrs["dc_mean_mm"] = float(np.max(np.abs(np.mean(values, axis=0))))
    sampled = (
        values[coordinates.left_index.values]
        * (1 - coordinates.right_weight.values)[:, None, None, None]
        + values[coordinates.right_index.values]
        * coordinates.right_weight.values[:, None, None, None]
    )
    selected = (coordinates.observation.values >= np.datetime64("2003-01-01")) & (
        coordinates.observation.values < np.datetime64("2023-01-01")
    )
    coordinates["observation_is_contemporary"] = ("observation", selected)
    coordinates.attrs["observation_resampling_max_residual_mm"] = (
        float(np.max(np.abs(sampled[selected] - observations.values[selected] - offsets.values)))
        if selected.any()
        else 0.0
    )
    coordinates.attrs["join_epoch"] = "2003-01-01T00:00:00"
    coordinates.attrs["endpoint_support"] = (
        "linear interpolation where bracketed; hold last otherwise outside observations"
    )


def pole_anomalies(pole: xr.Dataset) -> np.ndarray:
    """
    Computes IERS signed anomalies in radians with the 2018 secular-pole update.
    """

    epochs = np.asarray(pole.pole_epoch.values, dtype=float)

    if epochs.size < 2 or epochs[0] != 1900 or not np.all(np.diff(epochs) > 0):

        raise ValueError("Pole epochs must increase uniquely from 1900.")

    for name in ("pole_x_arcsec", "pole_y_arcsec"):

        if pole[name].attrs.get("units") != "arcsec" or not np.isfinite(pole[name].values).all():

            raise ValueError("Pole coordinates must contain finite declared arcseconds.")

    secular_x = (55 + 1.677 * (epochs - 2000)) / 1000
    secular_y = (320.5 + 3.460 * (epochs - 2000)) / 1000
    radians = np.pi / (180 * 3600)
    anomalies = (
        np.column_stack(
            (
                pole.pole_x_arcsec.values - secular_x,
                -(pole.pole_y_arcsec.values - secular_y),
            )
        )
        * radians
    )
    return anomalies


def prepare_pole_history(pole: xr.Dataset, time_axis: TimeAxis) -> xr.Dataset:
    """
    Holds first IERS anomalies physically; closes numerically before the plateau without demeaning.
    """

    coordinates = time_axis.coordinates
    count = int(coordinates.attrs["physical_forward_count"])
    seconds = coordinates.time.values[:count]
    pole = extend_c01(pole, max(2023.0, 1900 + float(seconds[-1]) / SECONDS_PER_YEAR))
    anomalies = pole_anomalies(pole)
    pole_seconds = (pole.pole_epoch.values - 1900) * SECONDS_PER_YEAR

    if pole_seconds[-1] < float(coordinates.attrs["physical_end_seconds"]):

        raise ValueError("Pole source does not bracket the physical record endpoint.")

    values = np.stack([np.interp(seconds, pole_seconds, column) for column in anomalies.T], axis=1)
    plateau = float(coordinates.attrs["plateau_start_seconds"])
    fraction = np.clip((seconds - seconds[0]) / (plateau - seconds[0]), 0, 1)
    closure = 3 * fraction**2 - 2 * fraction**3
    values[seconds < plateau] = closure[seconds < plateau, None] * anomalies[0]
    extended = extend_series(values, int(coordinates.attrs["bridge_intervals"]))
    return xr.Dataset(
        {
            "m1": ("time", extended[:, 0], {"units": "rad"}),
            "m2": ("time", extended[:, 1], {"units": "rad"}),
        },
        coords={"time": coordinates.time},
        attrs={
            **pole.attrs,
            "secular_pole": "IERS 2018 linear update; epochs in 365.25-day years",
            "physical_prehistory": "hold_first anomaly",
            "numerical_closure": "Hermite ramp outside physical plateau; antisymmetric mirror",
            "signs": "m1=x-xs; m2=-(y-ys)",
        },
    )


@dataclass(frozen=True)
class HistoricalScaling:
    """
    Borrows read-only scalar knots and original source trend targets.
    """

    scalar: np.ndarray
    source_slope: float
    target_historical_trend_mm_per_year: float


@dataclass(frozen=True)
class PreparedHistory:
    """
    Owns compact observation constraints and shared temporal metadata for fresh trials.
    """

    spec: RunSpec
    axis: TimeAxis
    geometry: FourierGeometry
    observations: np.ndarray
    trend: np.ndarray
    flags: xr.DataArray
    scaling: HistoricalScaling

    @property
    def sampling(self) -> SamplingPlan:
        """
        Uses computational dates for trends and original observation dates for monthly mode.
        """

        return sampling_from_axis(self.axis, computational_mesh=self.spec.mode == "trend")

    def join_offsets(self, denominator: float) -> np.ndarray:
        """
        Returns packed float32 offsets without changing the original observations.
        """

        if not np.isfinite(denominator) or denominator <= 0:

            raise ValueError("Historical normalization denominator must be finite and positive.")

        join = float(date_seconds(np.array(["2003-01-01"], dtype="datetime64[s]"))[0])
        source = date_seconds(self.axis.coordinates.observation.values)
        offsets = self.scaling.scalar[-1] * self.trend / (self.scaling.source_slope * denominator)

        if self.spec.mode == "monthly":

            for mode in range(self.trend.size):

                offsets[mode] -= np.interp(join, source, self.observations[:, mode])

        return np.asarray(offsets, dtype=np.float32)


def prepare_history(spec: RunSpec, inputs: xr.Dataset) -> PreparedHistory:
    """
    Freezes original packed constraints once, without allocating extended scientific fields.
    """

    observations, flags, trend = contemporary_constraints(spec, inputs)
    axis = build_time_axis(spec.settings.time, observations.observation)
    geometry = geometry_from_axis(axis)
    cosine, degree, order = mode_indices(spec.settings.spatial.harmonic_limit).T
    packed = np.asarray(observations.values[:, cosine, degree, order], dtype=np.float32)
    packed_trend = np.asarray(trend.values[cosine, degree, order], dtype=np.float32)
    scaling = prepare_scaling(spec, inputs, geometry)

    for values in (packed, packed_trend):

        values.setflags(write=False)

    return PreparedHistory(
        spec,
        axis,
        geometry,
        packed,
        packed_trend,
        flags.copy(deep=True),
        scaling,
    )


def history_batches(
    prepared: PreparedHistory, denominator: float, harmonic_width: int = 256
) -> Iterator[HistoryBatch]:
    """
    Transfers complete float32 histories by mode batch, rebuilding each trial from originals.
    """

    offsets = prepared.join_offsets(denominator)
    geometry = prepared.geometry

    for block in batch_slices(prepared.trend.size, harmonic_width):

        values = np.empty((geometry.sample_count, block.stop - block.start), dtype=np.float32)

        for local, mode in enumerate(range(block.start, block.stop)):

            values[:, local] = history_column(prepared, denominator, mode, offsets[mode])

        centre = geometry.sample_count // 2
        values[centre] = 0
        values[centre + 1 :] = -values[:centre][::-1]
        slopes = history_statistics(prepared, values)
        batch = HistoryBatch(block.start, block.stop, values, slopes)
        validate_history_batch(batch, geometry, prepared.trend.size)
        yield batch
        del batch, values


def history_column(
    prepared: PreparedHistory, denominator: float, mode: int, offset: float
) -> np.ndarray:
    """
    Builds one complete harmonic using bounded interpolation and the shared cubic extension.
    """

    geometry = prepared.geometry
    seconds = geometry.seconds[: geometry.physical_forward_count]
    join = float(date_seconds(np.array(["2003-01-01"], dtype="datetime64[s]"))[0])
    modern = seconds >= join
    forward = np.asarray(
        prepared.scaling.scalar[:-1]
        * prepared.trend[mode]
        / (prepared.scaling.source_slope * denominator),
        dtype=np.float32,
    )

    if prepared.spec.mode == "trend":

        dates = np.datetime64(ORIGIN, "s") + seconds[modern].astype("timedelta64[s]")
        elapsed = decimal_years(xr.DataArray(dates, dims="time")).values - 2003
        contemporary = elapsed * prepared.trend[mode]

    else:

        contemporary = np.interp(
            seconds[modern],
            date_seconds(prepared.axis.coordinates.observation.values),
            prepared.observations[:, mode],
        )

    forward[modern] = contemporary + offset
    forward[seconds < geometry.physical_bounds_seconds[0]] = 0
    return np.asarray(make_antisymmetric(forward, geometry.bridge_intervals), dtype=np.float32)


def history_statistics(prepared: PreparedHistory, values: np.ndarray) -> np.ndarray:
    """
    Reduces the complete historical window before the transferred batch is retired.
    """

    selected = prepared.axis.coordinates.historical.values
    dates = np.datetime64(ORIGIN, "s") + prepared.geometry.seconds[selected].astype(
        "timedelta64[s]"
    )
    years = decimal_years(xr.DataArray(dates, dims="time")).values
    return historical_trend(values[selected], years)


def prepare_scaling(
    spec: RunSpec, inputs: xr.Dataset, geometry: FourierGeometry
) -> HistoricalScaling:
    """
    Prepares immutable scalar history and source targets once for all normalization trials.
    """

    seconds = geometry.seconds[: geometry.physical_forward_count]
    join = float(date_seconds(np.array(["2003-01-01"], dtype="datetime64[s]"))[0])
    scalar, slope = historical_scalar(spec, inputs, np.append(seconds, join))
    years = np.asarray(inputs.year.values, dtype=float)
    target = float(
        np.polyfit(years[years < 2003] - 1900, inputs.history_mm.values[years < 2003], 1)[0]
    )

    scalar = scalar.astype(np.float32)
    scalar.setflags(write=False)
    return HistoricalScaling(scalar, slope, target)


def sample_observations(coefficients: xr.DataArray, axis: TimeAxis) -> xr.DataArray:
    """
    Maps a uniform corrected history to its original Gregorian observation epochs.
    """

    mapping = axis.coordinates
    left = coefficients.isel(time=mapping.left_index).drop_vars("time")
    right = coefficients.isel(time=mapping.right_index).drop_vars("time")
    sampled = left * (1 - mapping.right_weight) + right * mapping.right_weight
    sampled.attrs = {"units": "mm", "resampling": "linear on physical seconds"}
    return sampled.transpose("observation", "cs", "degree", "order")


def corrected_trend(coefficients: xr.DataArray, axis: TimeAxis, historical: bool) -> xr.DataArray:
    """
    Fits Gregorian trends on retained historical samples or original contemporary dates.
    """

    if historical or axis.coordinates.sizes.get("observation", 0) == 0:

        mask = axis.coordinates.historical if historical else axis.coordinates.contemporary
        selected = coefficients.isel(time=np.flatnonzero(mask.values))
        dates = np.datetime64(ORIGIN, "s") + selected.time.values.astype("timedelta64[s]")
        selected = selected.assign_coords(time=dates)
        return compute_time_trend(selected).trend

    selected = sample_observations(coefficients, axis)
    dates = selected.observation.values
    retained = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))
    return compute_time_trend(
        selected.isel(observation=np.flatnonzero(retained)), "observation"
    ).trend
