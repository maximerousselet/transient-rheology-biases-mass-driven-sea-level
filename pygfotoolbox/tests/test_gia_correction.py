"""
Checks cached model selection, coordinate alignment, and the GIA subtraction sign and units.
"""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from pyGFOToolbox import GRACECollectionGrid
from pyGFOToolbox.correction import correct_for_gia

MODEL = "Tellus_GIA_L3_PELTIER_ICE6G-D_1-DEG_v1.0.nc"


def test_cached_gia_alignment_and_trend() -> None:
    """
    Interpolates shifted coordinates even with identical shapes and subtracts cm/year rates.
    """

    coordinates = np.array([-3.0, -1.0, 1.0, 3.0])
    model = xr.DataArray(
        coordinates[:, None] + 2 * coordinates[None, :],
        dims=("lat", "lon"),
        coords={"lat": coordinates, "lon": coordinates},
    )
    target = np.array([-2.5, -0.5, 1.5, 3.5])
    dates = [dt.date(2003, 1, 1), dt.date(2004, 1, 1)]
    collection = GRACECollectionGrid()
    collection.data = xr.DataArray(
        np.zeros((2, 4, 4)),
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": target, "lon": target},
    )

    with (
        patch("pyGFOToolbox.correction.gia_signal.os.listdir", return_value=[MODEL]),
        patch("pyGFOToolbox.correction.gia_signal.read_gia_model", return_value=model),
        patch("pyGFOToolbox.correction.gia_signal.download_data") as download,
    ):

        corrected = correct_for_gia(collection, gia_model="PELTIER")
        download.assert_not_called()

    rate = target[:, None] + 2 * target[None, :]
    np.testing.assert_allclose(corrected.data[1] - corrected.data[0], -rate, atol=1e-10)
    np.testing.assert_allclose(corrected.data.mean("date"), 0, atol=1e-10)
    np.testing.assert_array_equal(collection.data, 0)


def test_missing_requested_gia_model() -> None:
    """
    Rejects an unavailable model instead of substituting a different physical correction.
    """

    with (
        patch("pyGFOToolbox.correction.gia_signal.os.listdir", return_value=[MODEL]),
        pytest.raises(FileNotFoundError, match="CARON"),
    ):

        correct_for_gia(GRACECollectionGrid(), gia_model="CARON")
