"""
Maps Gregorian observations and astronomical prehistory onto uniform physical seconds.
"""

from dataclasses import replace

import numpy as np
import xarray as xr

from .contracts import LoadMode, TimeAxis, TimePolicy

SECONDS_PER_YEAR = 31557600.0
ORIGIN = "1900-01-01T00:00:00"

__all__ = [
    "SECONDS_PER_YEAR",
    "ORIGIN",
    "year_seconds",
    "date_seconds",
    "build_time_axis",
    "time_geometry",
    "product_time_policy",
]


def product_time_policy(policy: TimePolicy, product: str, mode: LoadMode = "monthly") -> TimePolicy:
    """
    Samples trends and non-MSSA products three times per Julian year.
    """

    if product == "filled_mssa" and mode == "monthly":

        return policy

    return replace(policy, time_step_seconds=SECONDS_PER_YEAR / 3)


def date_seconds(dates: np.ndarray) -> np.ndarray:
    """
    Computes actual Gregorian elapsed seconds from 1900 without nanosecond overflow.
    """

    if not np.issubdtype(np.asarray(dates).dtype, np.datetime64):

        raise ValueError("Observation coordinates must be Gregorian dates, not numeric epochs.")

    values = np.asarray(dates, dtype="datetime64[s]")

    if np.isnat(values).any():

        raise ValueError("Observation dates must be valid Gregorian dates.")

    return np.asarray((values - np.datetime64(ORIGIN, "s")) / np.timedelta64(1, "s"), dtype=float)


def year_seconds(years: np.ndarray) -> np.ndarray:
    """
    Uses Julian durations before 1900 and actual Gregorian year fractions thereafter.
    """

    values = np.asarray(years, dtype=float)

    if not np.isfinite(values).all():

        raise ValueError("Numeric years must be finite.")

    result = (values - 1900) * SECONDS_PER_YEAR
    modern = values >= 1900
    integral = np.floor(values[modern]).astype(int)
    starts = np.array(
        [np.datetime64(f"{year:04d}-01-01", "s") for year in integral], dtype="datetime64[s]"
    )
    ends = np.array(
        [np.datetime64(f"{year + 1:04d}-01-01", "s") for year in integral], dtype="datetime64[s]"
    )
    result[modern] = date_seconds(starts) + (values[modern] - integral) * (
        (ends - starts) / np.timedelta64(1, "s")
    )
    return result


def time_geometry(policy: TimePolicy, support_end: float) -> xr.Dataset:
    """
    Constructs full odd-length geometry and extraction masks before observation mapping.
    """

    step = policy.time_step_seconds
    plateau = float(year_seconds(np.array([policy.plateau_start_year]))[0])
    bridge_intervals = max(2, int(np.ceil(policy.bridge_years * SECONDS_PER_YEAR / step)))
    bridge_intervals += bridge_intervals % 2
    start = plateau - bridge_intervals * step
    end = float(date_seconds(np.array(["2023-01-01"], dtype="datetime64[s]"))[0])
    physical_count = int(np.ceil((max(end, support_end) - start) / step)) + 1
    count = 2 * physical_count + bridge_intervals - 1
    time = start + np.arange(count, dtype=float) * step
    mirror = np.arange(count - 1, -1, -1, dtype=np.int64)
    forward = np.arange(count) < physical_count
    physical = forward & (time >= plateau) & (time < end)
    join = float(date_seconds(np.array(["2003-01-01"], dtype="datetime64[s]"))[0])

    return xr.Dataset(
        {
            "historical": ("time", physical & (time >= 0) & (time < join)),
            "contemporary": ("time", physical & (time >= join)),
            "physical_record": ("time", physical),
            "bridge": (
                "time",
                (np.arange(count) >= physical_count) & (np.arange(count) < count - physical_count),
            ),
            "boundary_closure": ("time", forward & (time < plateau)),
            "numerical_support": ("time", forward & (time >= end)),
            "mirror_index": ("time", mirror),
        },
        coords={"time": time, "frequency": np.fft.fftfreq(count, step)},
        attrs={
            "physical_forward_count": physical_count,
            "bridge_intervals": bridge_intervals,
            "effective_bridge_seconds": bridge_intervals * step,
            "plateau_start_seconds": plateau,
            "physical_end_seconds": end,
            "time_step_seconds": step,
            "pre1900_calendar": "astronomical years, 365.25 days/year, anchored at 1900-01-01",
            "boundary_closure": "zero-to-first-pole-anomaly Hermite ramp before physical plateau",
        },
    )


def build_time_axis(policy: TimePolicy, observations: xr.DataArray) -> TimeAxis:
    """
    Includes an outer numerical closure before the approved physical plateau and its mirror.
    """

    step = policy.time_step_seconds

    if (
        not np.isfinite(step)
        or step <= 0
        or not np.isfinite(policy.plateau_start_year)
        or policy.plateau_start_year >= 1900
    ):

        raise ValueError("Require positive sampling/bridge and a finite pre-1900 plateau start.")

    if not np.isfinite(policy.bridge_years) or policy.bridge_years <= 0:

        raise ValueError("Require a finite positive bridge duration.")

    dates = np.asarray(observations.values, dtype="datetime64[s]")
    seconds = date_seconds(observations.values)

    if dates.ndim != 1 or not np.all(np.diff(seconds) > 0):

        raise ValueError("Observations must be one-dimensional, unique and increasing.")

    coordinates = time_geometry(policy, float(seconds[-1]) if seconds.size else 0)
    time = coordinates.time.values
    physical_count = int(coordinates.attrs["physical_forward_count"])
    plateau = float(coordinates.attrs["plateau_start_seconds"])

    if seconds.size and (seconds[0] < plateau or seconds[-1] > time[physical_count - 1]):

        raise ValueError("Observation mapping would extrapolate the physical uniform grid.")

    right = np.searchsorted(time[:physical_count], seconds, side="right")
    right = np.clip(right, 1, physical_count - 1).astype(np.int64)
    left = right - 1
    weights = (seconds - time[left]) / step

    if seconds.size:

        coordinates["observation_endpoint_support"] = (
            "time",
            (np.arange(len(time)) < physical_count) & (time > seconds[-1]),
        )

    coordinates = coordinates.assign_coords(observation=dates)
    coordinates["observation_seconds"] = ("observation", seconds)
    coordinates["left_index"] = ("observation", left)
    coordinates["right_index"] = ("observation", right)
    coordinates["right_weight"] = ("observation", weights)
    return TimeAxis(coordinates=coordinates, origin=ORIGIN)
