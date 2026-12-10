"""
Verifies diagnostic interval ownership, analytic trends and fixed coarse information.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.acceptance import (
    coastal_load,
    disk_land_mask,
    grid_diagnostic,
    twenty_degree_diagnostic,
)
from load_models.cli import main
from load_models.contracts import BatchPolicy, EwhReference, InputProvenance
from load_models.jobs import build_slurm_script, worker_command
from load_models.trends import decimal_years


def observation_fixture() -> xr.Dataset:
    """
    Supplies a constant spatial trend with extreme out-of-window values and serialized flags.
    """

    dates = xr.DataArray(
        np.array(
            ["2002-12-15", "2003-01-15", "2012-07-15", "2022-12-15", "2023-01-15"],
            dtype="datetime64[ns]",
        ),
        dims="time",
    )
    years = decimal_years(dates).values
    values = np.broadcast_to((3 * (years - 2003))[:, None, None], (5, 18, 36)).copy()
    values[[0, -1]] = 1e10

    return xr.Dataset(
        {
            "ewh": (("time", "lat", "lon"), values, {"units": "mm"}),
            "interpolated": ("time", np.array([0, 0, 1, 0, 0], dtype=np.int8)),
        },
        coords={
            "time": dates.values,
            "lat": np.arange(85, -90, -10),
            "lon": np.arange(-175, 180, 10),
        },
    )


def test_diagnostic_analytic_trend_and_interval() -> None:
    """
    Excludes both outside epochs and preserves an exact uniform 3 mm/year trend and flags.
    """

    result = twenty_degree_diagnostic(observation_fixture())
    np.testing.assert_allclose(result.trend, 3, atol=1e-14)
    np.testing.assert_array_equal(result.interpolated, [False, True, False])
    assert result.attrs["projection_rank"] == 81
    assert float(result.trend_harmonics.sel(cs="C", degree=0, order=0)) == pytest.approx(3)


@pytest.mark.parametrize("invalid_flag", [-1, 2])
def test_diagnostic_invalid_flags(invalid_flag: int) -> None:
    """
    Rejects nonbinary flags before preparing Boolean input for downstream histories.
    """

    dataset = observation_fixture()
    dataset.interpolated.values[2] = invalid_flag

    with pytest.raises(ValueError, match="zero/one"):

        twenty_degree_diagnostic(dataset)


def test_disk_geometry_and_unchanged_grid() -> None:
    """
    Checks the disk definition and refuses independently refined correction grids.
    """

    provenance = InputProvenance(Path("/synthetic"), "synthetic", 0, "reference", "analytic", ())
    reference = EwhReference(
        load_potential=xr.DataArray(
            [-1.0] + [0.0] * 8, dims="degree", coords={"degree": np.arange(9)}
        ),
        earth_radius_m=6371000,
        earth_density_kg_m3=5514,
        water_density_kg_m3=1000,
        provenance=provenance,
        reference_frame="synthetic",
    )

    with pytest.raises(ValueError, match="unchanged observation grid"):

        coastal_load(reference, 10)

    latitudes = xr.DataArray([-46.0, -45.0, 0.0, 45.0, 46.0], dims="lat")
    longitudes = xr.DataArray([-180.0, -136.0, -135.0, -90.0, -45.0, -44.0, 0.0, 180.0], dims="lon")
    land = disk_land_mask(latitudes, longitudes)
    assert land.sel(lat=0, lon=-90).item()
    assert land.sel(lat=45, lon=-90).item()
    assert land.sel(lat=0, lon=-135).item()
    assert land.sel(lat=0, lon=-45).item()
    assert not land.sel(lat=[-46, 46]).any().item()
    assert not land.sel(lon=[-180, 0, 180]).any().item()
    assert not land.sel(lat=45, lon=-135).item()
    equivalent = disk_land_mask(
        xr.DataArray([0.0], dims="lat"), xr.DataArray([225.0, 270.0, 315.0, 360.0], dims="lon")
    )
    np.testing.assert_array_equal(equivalent.values, [[True, True, True, False]])


def test_scientific_grid_must_remain_native() -> None:
    """
    Rejects coarsening in numerical comparisons and refinement even in pipeline checks.
    """

    with pytest.raises(ValueError, match="native input grid"):

        grid_diagnostic(observation_fixture(), 20, 8)

    with pytest.raises(ValueError, match="must not refine"):

        grid_diagnostic(observation_fixture(), 5, 8, pipeline_smoke_test=True)

    assert (
        "pipeline check only"
        in twenty_degree_diagnostic(observation_fixture()).attrs["validation_scope"]
    )


def test_native_coordinates_are_not_interpolated() -> None:
    """
    Preserves the original retained input values and coordinates for numerical comparisons.
    """

    dataset = observation_fixture()
    result = grid_diagnostic(dataset, spacing_degrees=10, harmonic_limit=8)
    xr.testing.assert_identical(result.ewh, dataset.ewh.isel(time=slice(1, 4)))
    assert result.attrs["resampling"] == "none; native input coordinates"


def test_execution_batch_controls(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Forwards all execution bounds identically to worker and scheduler commands.
    """

    batches = BatchPolicy(7, 11, 13)
    command = worker_command(tmp_path / "manifest", tmp_path / "results", 1, batches)
    script = build_slurm_script(tmp_path / "manifest", tmp_path / "results", batches)

    for option, width in (("--harmonic-width", 7), ("--frequency-width", 11), ("--time-width", 13)):

        assert command[command.index(option) + 1] == str(width)
        assert f"{option} {width}" in script

    assert (
        main(["worker", "--manifest", str(tmp_path), "--index", "1", "--frequency-width", "0"]) == 1
    )
    assert "All batch widths must be positive." in capsys.readouterr().err
