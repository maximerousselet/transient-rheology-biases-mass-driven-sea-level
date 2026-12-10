"""
Checks calendar time, masked OLS fits, and the toolbox collection interface.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models import compute_grace_trend, compute_time_trend, decimal_years, load_grace_solution


@dataclass
class Collection:
    """
    Supplies the same structural interface as a gridded toolbox collection.
    """

    data: xr.DataArray
    unit: str = "Equivalent Water Height [cm]"


def sample_field() -> xr.DataArray:
    """
    Creates irregular dates spanning leap years, with independent pixel trends.
    """

    dates = np.array(
        ["2019-01-01", "2020-07-02", "2021-02-01", "2023-01-01"], dtype="datetime64[ns]"
    )
    time = xr.DataArray(dates, dims="time", coords={"time": dates})
    elapsed = decimal_years(time).values - 2020
    values = 7 + elapsed[:, None] * np.array([2.0, -3.0, 0.0, 5.0])
    values[1, 1] = np.nan
    values[:, 2] = np.nan
    values[1:, 3] = np.nan
    return xr.DataArray(
        values, dims=("time", "cell"), coords={"time": dates}, attrs={"units": "mm"}
    )


def test_masked_trends() -> None:
    """
    Recovers irregular-calendar slopes, omits NaNs, and preserves underdetermined cells.
    """

    field = sample_field()
    original = field.copy(deep=True)
    result = compute_time_trend(field)
    np.testing.assert_allclose(result.trend.values, [2, -3, np.nan, np.nan], atol=1e-12)
    np.testing.assert_array_equal(result.n_obs, [4, 3, 0, 1])
    np.testing.assert_allclose(result.trend_stderr.values[:2], 0, atol=1e-12)
    assert result.trend.attrs["units"] == "mm yr-1"
    xr.testing.assert_identical(field, original)
    index = np.isfinite(field.values[:, 1])
    reference = np.polyfit(decimal_years(field.time).values[index], field.values[index, 1], 1)
    np.testing.assert_allclose(result.trend.values[1], reference[0], atol=1e-10)


def test_calendar_and_collection() -> None:
    """
    Uses actual Gregorian year lengths and converts collection centimetres to millimetres.
    """

    time = xr.DataArray(np.array(["2020-01-01", "2020-07-02"], dtype="datetime64[ns]"), dims="time")
    np.testing.assert_array_equal(decimal_years(time), [2020, 2020.5])
    field = sample_field().rename(time="date")
    result = compute_grace_trend(Collection(field))
    np.testing.assert_allclose(result.trend.values[:2], [20, -30], atol=1e-12)
    assert result.trend.attrs["units"] == "mm yr-1"


def test_invalid_time_and_units() -> None:
    """
    Rejects ambiguous or unidentifiable fits and unsupported collection units.
    """

    field = sample_field()

    with pytest.raises(ValueError, match="strictly increasing"):

        compute_time_trend(field.isel(time=[1, 0, 2]))

    with pytest.raises(ValueError, match="strictly increasing"):

        compute_time_trend(field.isel(time=[0, 0]))

    with pytest.raises(ValueError, match="valid dates"):

        compute_time_trend(field.assign_coords(time=[np.datetime64("NaT", "ns")] * 4))

    with pytest.raises(ValueError, match="Unsupported"):

        compute_grace_trend(Collection(field, unit="unknown"))

    field.values[0, 0] = np.inf

    with pytest.raises(ValueError, match="infinities"):

        compute_time_trend(field)


def test_noisy_fit_uncertainty() -> None:
    """
    Matches an independent least-squares covariance calculation, including two-epoch fits.
    """

    field = sample_field().isel(cell=0) + xr.DataArray([1.0, -2.0, 0.5, 1.5], dims="time")
    result = compute_time_trend(field)
    years = decimal_years(field.time).values
    design = np.column_stack([np.ones(4), years - years.mean()])
    coefficients = np.linalg.lstsq(design, field.values, rcond=None)[0]
    variance = np.sum((field.values - design @ coefficients) ** 2) / 2
    expected = np.sqrt((variance * np.linalg.inv(design.T @ design))[1, 1])
    np.testing.assert_allclose(result.trend, coefficients[1])
    np.testing.assert_allclose(result.trend_stderr, expected)
    assert np.isnan(compute_time_trend(field.isel(time=[0, 2])).trend_stderr)


@pytest.mark.parametrize("units,scale", [("mm", 1.0), ("cm", 10.0), ("m", 1000.0)])
def test_grace_export_selection(tmp_path: Path, units: str, scale: float) -> None:
    """
    Normalizes exported units and selects dates/observations without modifying source bytes.
    """

    source = tmp_path / "solution.nc"
    field = xr.DataArray(
        np.arange(16, dtype=float).reshape(4, 2, 2),
        dims=("time", "lat", "lon"),
        coords={"time": sample_field().time, "lat": [-45, 45], "lon": [0, 180]},
        attrs={"units": units},
    )
    dataset = xr.Dataset({"ewh": field, "interpolated": ("time", [0, 1, 0, 0])})
    dataset.attrs["processing"] = "synthetic"
    dataset.to_netcdf(source, engine="scipy")
    original = source.read_bytes()
    selected = load_grace_solution(source, start="2020-01-01", end="2021-12-31", observed_only=True)
    np.testing.assert_array_equal(selected.values, field.values[2:3] * scale)
    assert selected.attrs["units"] == "mm"
    assert "synthetic" in selected.attrs["source_processing"]
    assert source.read_bytes() == original

    dataset.interpolated.values[0] = 2
    dataset.to_netcdf(source, engine="scipy")

    with pytest.raises(ValueError, match="zero or one"):

        load_grace_solution(source, observed_only=True)

    dataset = dataset.drop_vars("interpolated")
    dataset.to_netcdf(source, engine="scipy")

    with pytest.raises(ValueError, match="requires interpolated"):

        load_grace_solution(source, observed_only=True)

    dataset.ewh.attrs["units"] = "unknown"
    dataset.to_netcdf(source, engine="scipy")

    with pytest.raises(ValueError, match="Unsupported"):

        load_grace_solution(source)
