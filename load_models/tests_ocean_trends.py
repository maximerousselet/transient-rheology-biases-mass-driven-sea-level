"""
Checks two-period scalar exports against full-field oracles and conditional groups.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_pipeline import compact_case

from load_models import pipeline
from load_models.contracts import BatchPolicy, OceanMeanTrendResult
from load_models.figure_products import degree_one_trend, map_trends
from load_models.harmonics import synthesise_packed
from load_models.histories import prepare_history
from load_models.manuscript_products import conditional_spread, mean_domain
from load_models.ocean_trends import PRODUCTS, HistoricalTrendCollector
from load_models.packing import mode_indices
from load_models.pipeline import run_compact_pipeline
from load_models.trends import compute_time_trend, decimal_years


def test_ocean_trend_reducer_periods(tmp_path: Path) -> None:
    """
    Recovers independent piecewise slopes on the two reporting windows without joining periods.
    """

    spec, inputs, unused_source, unused_kernel = compact_case(tmp_path)
    prepared = prepare_history(spec, inputs)
    dates = np.datetime64(prepared.geometry.origin, "s") + prepared.geometry.seconds.astype(
        "timedelta64[s]"
    )
    years = decimal_years(xr.DataArray(dates, dims="time")).values
    values = np.column_stack((2 * (years - 1900), -4 * (years - 1900)))
    contemporary = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))
    values[contemporary] = np.column_stack(
        (-3 * (years[contemporary] - 2003), 5 * (years[contemporary] - 2003))
    )
    collector = HistoricalTrendCollector(prepared, {})
    collector("geoid", slice(0, 2), values.astype(np.float32))
    np.testing.assert_allclose(collector.trends["geoid"][:, :2], [[2, -4], [-3, 5]], atol=1e-6)


def test_buffered_ocean_trend_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Matches full-field scalar oracles while skipping native maps and point residuals in summaries.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    spec = replace(spec, settings=replace(spec.settings, initial_normalization=2))
    eligible = inputs.ocean & (inputs.lon != inputs.lon.values[0])
    monkeypatch.setattr("load_models.ocean.coastal_ocean", lambda *unused_args: eligible)
    full = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    expected = map_trends(full, full.payload)
    degree_one = compute_time_trend(full.payload.fields.degree_one, "date").trend.values.reshape(-1)
    expected["degree_one_component"] = (
        ("lat", "lon"),
        synthesise_packed(
            np.where(
                mode_indices(spec.settings.spatial.harmonic_limit)[:, 1] == 1, degree_one, 0
            ).astype(np.float32)[None],
            eligible.lat,
            eligible.lon,
            spec.convention,
            1,
        )[0],
    )
    np.testing.assert_allclose(
        degree_one_trend(full, "degree_one"), expected.degree_one_component, atol=1e-6
    )
    monkeypatch.setattr(
        pipeline.CompactPipeline,
        "native_grid",
        Mock(side_effect=AssertionError("Native output allocated.")),
    )
    monkeypatch.setattr(
        "load_models.degree_one.sampled_ocean_residual",
        Mock(side_effect=AssertionError("Residual map allocated.")),
    )
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(9, 73, 29), None, {})
    assert isinstance(result, OceanMeanTrendResult)
    assert len(result.normalization.steps) >= 2
    assert result.normalization.converged == full.normalization.converged
    assert result.trends.sizes == {"period": 2}
    weights = full.payload.masks.area.where(eligible, 0)

    for product, field in {
        **PRODUCTS,
        "degree_one": "degree_one_component",
        "pole_tide": "pole_pattern",
    }.items():

        mean = (expected[field] * weights).sum() / weights.sum()
        assert result.trends[product].sel(period="contemporary").item() == pytest.approx(
            mean.item(), abs=2e-5
        )
    assert result.trends.after_leakage_correction_load.sel(
        period="historical"
    ).item() == pytest.approx(result.normalization.steps[-1].processed_trend_mm_per_year, abs=1e-6)
    assert result.trends.attrs["coastal_buffer_km"] == 300
    assert mean_domain(full) == mean_domain(result)


def test_conditional_spread_pinned_groups() -> None:
    """
    Holds nuisance settings fixed, excludes incomplete groups and rejects duplicate cells.
    """

    ensemble = xr.Dataset(
        {"trend": (("sample", "stage"), [[1], [3], [10], [16], [2], [np.nan]])},
        coords={
            "sample": range(6),
            "stage": ["after_leakage_correction_load"],
            "axis": ("sample", [0, 1, 0, 1, 0, 1]),
            "nuisance": ("sample", [0, 0, 1, 1, 2, 2]),
        },
    )
    np.testing.assert_array_equal(conditional_spread(ensemble, "axis"), [1, 3])
    duplicated = xr.concat([ensemble, ensemble.isel(sample=[0])], dim="sample")

    with pytest.raises(ValueError, match="duplicate"):

        conditional_spread(duplicated, "axis")
