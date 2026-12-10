"""
Projects unsmoothed GIA rates to geodesy harmonics and subtracts them before spatial filtering.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyshtools
import xarray as xr
from numpy.typing import NDArray
from tqdm.auto import tqdm

from pyGFOToolbox import GRACECollectionSH
from pyGFOToolbox.config import input_cache_dir as cache_dir
from pyGFOToolbox.sh import ewh_sh2geopotential_sh
from pyGFOToolbox.utils import date_datetime2decimal_year

__all__ = [
    "fit_latitude_mode",
    "grid_to_harmonics",
    "read_gia_harmonics",
    "correct_harmonic_gia",
]


def fit_latitude_mode(
    legendre: NDArray[np.float64],
    weights: NDArray[np.float64],
    amplitude: NDArray[np.complex128],
    order: int,
    lmax: int,
) -> pd.DataFrame:
    """
    Fits the cosine and sine coefficients of one Fourier order with area weights.
    """

    degrees = np.arange(order, lmax + 1)
    basis = legendre[:, degrees * (degrees + 1) // 2 + order] * weights[:, None]
    targets = np.column_stack((amplitude.real, -amplitude.imag)) * (
        1 if order == 0 else 2
    )
    solution, _, rank, _ = np.linalg.lstsq(
        basis, targets * weights[:, None], rcond=None
    )

    if rank != len(degrees):

        raise ValueError(f"Rank-deficient GIA projection at order {order}.")

    return pd.DataFrame(
        {"degree": degrees, "order": order, "C": solution[:, 0], "S": solution[:, 1]}
    )


def grid_to_harmonics(field: xr.DataArray, lmax: int) -> pd.DataFrame:
    """
    Fits real 4-pi harmonics to a global cell-centred grid, preserving the input units.
    """

    field = field.transpose("lat", "lon").sortby("lat").sortby("lon")
    latitude = np.asarray(field.lat.values, dtype=float)
    longitude = np.asarray(field.lon.values, dtype=float)
    values = np.asarray(field.values, dtype=float)

    if (
        lmax < 0
        or latitude.size <= lmax
        or longitude.size <= 2 * lmax
        or not np.isfinite(values).all()
    ):

        raise ValueError(
            "GIA projection requires a finite, sufficiently sampled global cell grid."
        )

    expected_latitude = np.linspace(
        -90 + 90 / latitude.size, 90 - 90 / latitude.size, latitude.size
    )

    if not np.allclose(np.diff(longitude), 360 / longitude.size) or not np.allclose(
        latitude, expected_latitude
    ):

        raise ValueError(
            "GIA projection requires regular global cell-centred coordinates."
        )

    weights = np.sqrt(np.cos(np.deg2rad(latitude)))
    legendre = np.array(
        [
            pyshtools.legendre.PlmBar(lmax, np.sin(np.deg2rad(lat)), csphase=1)
            for lat in latitude
        ]
    )
    fourier = np.fft.rfft(values, axis=1) / longitude.size
    modes = []

    for order in tqdm(range(lmax + 1), desc="Projecting unsmoothed GIA to harmonics"):

        amplitude = fourier[:, order] * np.exp(-1j * order * np.deg2rad(longitude[0]))
        modes.append(fit_latitude_mode(legendre, weights, amplitude, order, lmax))

    return pd.concat(modes).set_index(["degree", "order"]).sort_index()


def read_gia_harmonics(lmax: int) -> pd.DataFrame:
    """
    Reads cached unsmoothed Peltier EWH rates and returns dimensionless Stokes rates per year.
    """

    filename = Path(cache_dir) / "Tellus_GIA_L3_PELTIER_ICE6G-D_1-DEG_v1.0.nc"

    with xr.open_dataset(filename) as dataset:

        rate = dataset.GIA_mass_rate_0km_smooth

        if rate.attrs.get("units") != "m/year":

            raise ValueError("Unsmoothed GIA mass rates must have units m/year.")

        harmonics_cm = grid_to_harmonics(rate.load() * 100, lmax)

    return ewh_sh2geopotential_sh(harmonics_cm)


def correct_harmonic_gia(
    collection: GRACECollectionSH, rate: pd.DataFrame
) -> GRACECollectionSH:
    """
    Subtracts the centred linear Stokes rate without changing epochs or coefficient support.
    """

    corrected = collection.copy()
    years = np.array([date_datetime2decimal_year(date) for date in collection.date])
    factors = dict(zip(collection.date, years - years.mean()))
    index = corrected.data.index
    correction = rate.reindex(index.droplevel("date")).copy()

    if not np.isfinite(correction.values).all():

        raise ValueError("GIA rates do not cover every observed harmonic coefficient.")

    correction.index = index
    multipliers = np.array([factors[date] for date in index.get_level_values("date")])
    corrected.data = corrected.data - correction.mul(multipliers, axis=0)
    corrected.processing.append(
        "Corrected for GIA (PELTIER, unsmoothed harmonics, before filtering)"
    )
    corrected.update()
    return corrected
