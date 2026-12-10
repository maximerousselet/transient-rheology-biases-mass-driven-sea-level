"""
Defines the separately pinned uniform-continental-load spatial experiment.
"""

import numpy as np
import xarray as xr

__all__ = ["uniform_continental_observations"]


def uniform_continental_observations(prepared: xr.Dataset, masks: xr.Dataset) -> xr.Dataset:
    """
    Replaces land by its area-weighted mean at every date, retaining ocean cells and native dates.
    """

    prepared, masks = xr.align(prepared, masks, join="exact")
    ocean = masks.ocean.astype(bool)
    area = masks.cell_area_m2

    if prepared.ewh.dims != ("time", "lat", "lon") or prepared.ewh.attrs.get("units") != "mm":

        raise ValueError("Uniform continental observations require time/lat/lon EWH in mm.")

    if (
        not np.isfinite(prepared.ewh.values).all()
        or not np.isfinite(area.values).all()
        or np.any(area.values <= 0)
        or not bool(ocean.any())
        or bool(ocean.all())
    ):

        raise ValueError(
            "Uniform continents require finite native EWH, positive areas, land and ocean."
        )

    weights = area.where(~ocean, 0)
    mean = (prepared.ewh.astype(np.float64) * weights).sum(("lat", "lon")) / weights.sum()
    result = prepared.copy(deep=True)
    result["ewh"] = (
        xr.where(ocean, prepared.ewh, mean)
        .transpose("time", "lat", "lon")
        .astype(prepared.ewh.dtype)
    )
    result.ewh.attrs = dict(prepared.ewh.attrs)
    result.attrs["spatial_hypothesis"] = "uniform_continents/v1"
    result.attrs["continental_transformation"] = (
        "Per-date unbuffered geographic land area-weighted mean; ocean cells and all dates retained"
    )
    return result
