"""
Checks harmonic normalization, longitude phase, and GIA subtraction before filtering.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pyshtools
import pytest
import xarray as xr

from pyGFOToolbox import GRACECollectionSH
from pyGFOToolbox.correction.gia_harmonics import (
    correct_harmonic_gia,
    grid_to_harmonics,
)


@pytest.mark.parametrize("west", [0.5, -179.5])
def test_harmonic_projection(west: float) -> None:
    """
    Recovers known low and degree-96 harmonics on both global longitude conventions.
    """

    coefficients = np.zeros((2, 97, 97))
    coefficients[0, 2, 0] = 3
    coefficients[0, 5, 3] = 2
    coefficients[1, 5, 3] = -1
    coefficients[0, 96, 96] = 0.5
    field = xr.DataArray(
        pyshtools.expand.MakeGrid2D(
            coefficients,
            interval=1,
            north=89.5,
            south=-89.5,
            west=west,
            east=west + 359,
        ),
        dims=("lat", "lon"),
        coords={"lat": np.arange(89.5, -90, -1), "lon": west + np.arange(360)},
    )
    recovered = grid_to_harmonics(field, 96)
    degrees = recovered.index.get_level_values("degree").to_numpy(dtype=int)
    orders = recovered.index.get_level_values("order").to_numpy(dtype=int)
    np.testing.assert_allclose(
        recovered.C, coefficients[0, degrees, orders], atol=2e-13
    )
    np.testing.assert_allclose(
        recovered.S, coefficients[1, degrees, orders], atol=2e-13
    )


def test_subtracts_gia_before_filtering() -> None:
    """
    Removes a known rate before an anisotropic linear filter, preserving the time mean.
    """

    dates = [dt.date(2003, 1, 1), dt.date(2004, 1, 1)]
    collection = GRACECollectionSH()
    collection.data = pd.DataFrame(
        {"C": [10.0, 20.0, 12.0, 24.0], "S": [0.0, 0.0, 0.0, 0.0]},
        index=pd.MultiIndex.from_product(
            [dates, [2, 3], [0]], names=["date", "degree", "order"]
        ),
    )
    collection.update()
    rate = pd.DataFrame(
        {"C": [2.0, 4.0], "S": [0.0, 0.0]},
        index=pd.MultiIndex.from_product([[2, 3], [0]], names=["degree", "order"]),
    )
    corrected = correct_harmonic_gia(collection, rate)
    np.testing.assert_allclose(corrected.data.C, [11, 22, 11, 22])
    # Mixing degrees models the fact that the same operator must filter the GIA contribution.
    operator = np.array([[1.0, 0.2], [0.3, 0.5]])
    result = corrected.data.C.to_numpy().reshape(2, 2) @ operator.T
    np.testing.assert_allclose(result[0], result[1])
    np.testing.assert_allclose(collection.data.C, [10, 20, 12, 24])
    step = corrected.processing[-1]
    assert isinstance(step, str) and step.endswith("before filtering)")
