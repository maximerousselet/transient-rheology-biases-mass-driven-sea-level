"""
Validates cached Tellus GIA models, physical units, and the correction without downloads.
"""

import datetime as dt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from pyGFOToolbox import GRACECollectionGrid
from pyGFOToolbox.config import input_cache_dir as cache_dir
from pyGFOToolbox.correction import correct_for_gia
from pyGFOToolbox.grid import grid360to180


@pytest.mark.parametrize(
    ("model_name", "filename"),
    [
        ("PELTIER", "Tellus_GIA_L3_PELTIER_ICE6G-D_1-DEG_v1.0.nc"),
        ("WAHR", "Tellus_GIA_L3_A-WAHR_ICE5G-VM2_1-DEG_v1.0.nc"),
        ("CARON", "Tellus_GIA_L3_CARON-2018_1-DEG_v1.0.nc"),
    ],
)
def test_cached_gia_rate_and_units(model_name: str, filename: str) -> None:
    """
    Removes the selected physical rate from two epochs while retaining the mean and input.
    """

    with xr.open_dataset(Path(cache_dir) / filename) as dataset:

        source = dataset.GIA_mass_rate_300km_smooth
        assert source.attrs["units"] == "m/year"
        rate_metres = grid360to180(source.load())

    assert np.isfinite(rate_metres.values).all()
    collection = GRACECollectionGrid()
    collection.unit = "Equivalent Water Height [cm]"
    collection.data = xr.DataArray(
        np.full((2, *rate_metres.shape), 7.0),
        dims=("date", "lat", "lon"),
        coords={
            "date": [dt.date(2003, 1, 1), dt.date(2004, 1, 1)],
            "lat": rate_metres.lat,
            "lon": rate_metres.lon,
        },
    )

    with patch(
        "pyGFOToolbox.correction.gia_signal.download_data",
        side_effect=AssertionError("Scientific tests must not download inputs."),
    ):

        corrected = correct_for_gia(collection, gia_model=model_name)

    actual_rate_mm = (corrected.data[1] - corrected.data[0]) * 10
    np.testing.assert_allclose(
        actual_rate_mm, -rate_metres * 1000, rtol=1e-11, atol=2e-10
    )
    np.testing.assert_allclose(corrected.data.mean("date"), 7, atol=2e-12)
    np.testing.assert_array_equal(collection.data, 7)
    assert corrected.data.dims == collection.data.dims
    assert corrected.unit == collection.unit
