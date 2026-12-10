"""
Fits independent ordinary least-squares trends on labelled load fields.
"""

from typing import Protocol

import numpy as np
import xarray as xr

__all__ = [
    "GridCollection",
    "compute_grace_trend",
    "compute_time_trend",
    "decimal_years",
    "fit_linear",
]


class GridCollection(Protocol):
    """
    Describes the gridded EWH interface supplied by pyGFOToolbox.
    """

    data: xr.DataArray
    unit: str


def decimal_years(time: xr.DataArray) -> xr.DataArray:
    """
    Converts Gregorian dates to years using each calendar year's actual duration.
    """

    if np.issubdtype(time.dtype, np.number):

        raise ValueError("Time coordinates must be Gregorian dates, not numeric values.")

    dates = np.asarray(time.values, dtype="datetime64[ns]")

    if dates.ndim != 1 or np.isnat(dates).any():

        raise ValueError("Time must contain a one-dimensional array of valid dates.")

    starts = dates.astype("datetime64[Y]")
    ends = starts + np.timedelta64(1, "Y")
    fractions = (dates - starts) / (ends.astype("datetime64[ns]") - starts)
    years = starts.astype(int) + 1970 + fractions
    return xr.DataArray(years, dims=time.dims, coords=time.coords)


def compute_time_trend(field: xr.DataArray, time_dim: str = "time") -> xr.Dataset:
    """
    Fits intercept + linear time per cell; skips NaNs and reports slopes in input units/year.
    """

    if time_dim not in field.dims or time_dim not in field.coords:

        raise ValueError(f"Missing time dimension or coordinate: {time_dim}.")

    time = field[time_dim]
    years = decimal_years(time)

    if time.size < 2 or not np.all(np.diff(years.values) > 0):

        raise ValueError("At least two strictly increasing, unique dates are required.")

    if not np.issubdtype(field.dtype, np.number) or np.isinf(field.values).any():

        raise ValueError("Load values must be numeric and contain no infinities.")

    epoch = float(years.mean())
    slope, intercept, stderr, count = fit_linear(field, years - epoch, time_dim)
    result = xr.Dataset(
        {"trend": slope, "intercept": intercept, "trend_stderr": stderr, "n_obs": count}
    )
    units = str(field.attrs.get("units", "input_units"))
    result.trend.attrs = {"units": f"{units} yr-1", "long_name": "Linear load trend"}
    result.intercept.attrs = {"units": units, "reference_decimal_year": epoch}
    result.trend_stderr.attrs = {
        "units": f"{units} yr-1",
        "assumption": "Independent homoscedastic residuals; not correlated GRACE uncertainty",
    }
    result.attrs = {
        "trend_model": "OLS intercept + linear decimal-year time; no seasonal terms",
        "reference_decimal_year": epoch,
        "first_epoch": str(time.values[0]),
        "last_epoch": str(time.values[-1]),
        "missing_values": "NaNs omitted independently per cell; fewer than two yield NaN",
    }
    return result


def fit_linear(
    field: xr.DataArray, elapsed: xr.DataArray, time_dim: str
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Calculates masked OLS coefficients and independent-residual standard errors.
    """

    valid = field.notnull()
    count = valid.sum(time_dim)
    mean_time = elapsed.where(valid).sum(time_dim) / count.where(count > 0)
    mean_load = field.sum(time_dim, skipna=True) / count.where(count > 0)
    centred_time = elapsed - mean_time
    spread = (centred_time**2).where(valid).sum(time_dim)
    slope = (centred_time * (field - mean_load)).sum(time_dim, skipna=True) / spread.where(
        spread > 0
    )
    slope = slope.where(count >= 2)
    intercept = mean_load - slope * mean_time
    residual = field - intercept - slope * elapsed
    variance = (residual**2).sum(time_dim, skipna=True) / (count - 2).where(count > 2)
    stderr = (variance / spread.where(spread > 0)) ** 0.5
    return slope, intercept, stderr, count


def compute_grace_trend(collection: GridCollection) -> xr.Dataset:
    """
    Fits a pyGFOToolbox gridded collection, converting its declared EWH units to mm/year.
    """

    units = {"Equivalent Water Height [cm]": 10.0, "cm": 10.0, "mm": 1.0, "m": 1000.0}

    if collection.unit not in units:

        raise ValueError(f"Unsupported EWH collection unit: {collection.unit}.")

    field = collection.data * units[collection.unit]
    field.attrs = {"units": "mm"}
    return compute_time_trend(field, time_dim="date")
