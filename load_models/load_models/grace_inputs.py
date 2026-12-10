"""
Reads processed GRACE EWH exports for trend figures.
"""

import json
from pathlib import Path

import numpy as np
import xarray as xr

__all__ = ["load_grace_solution"]


def load_grace_solution(
    source: Path,
    *,
    start: str | None = None,
    end: str | None = None,
    observed_only: bool = False,
) -> xr.DataArray:
    """
    Loads mm/cm/m EWH exports and optionally removes reconstructed epochs before fitting.
    """

    with xr.open_dataset(source) as dataset:

        if "ewh" not in dataset or set(dataset.ewh.dims) != {"time", "lat", "lon"}:

            raise ValueError("Expected ewh(time, lat, lon) in the processed NetCDF solution.")

        field = dataset.ewh.load()
        field.attrs["source_processing"] = json.dumps(dict(dataset.attrs), default=str)

        if observed_only:

            if "interpolated" not in dataset or dataset.interpolated.dims != ("time",):

                raise ValueError("Observed-only selection requires interpolated(time) flags.")

            flags = dataset.interpolated.load()

            if not np.isin(flags.values, [0, 1]).all():

                raise ValueError("Interpolation flags must contain only zero or one.")

            field = field.where(flags == 0, drop=True)

    units = str(field.attrs.get("units", ""))
    scales = {"mm": 1.0, "cm": 10.0, "m": 1000.0}

    if units not in scales:

        raise ValueError(f"Unsupported or missing EWH units: {units}.")

    metadata = dict(field.attrs)
    field = field.sel(time=slice(start, end)) * scales[units]
    field.attrs = {**metadata, "units": "mm"}
    return field
