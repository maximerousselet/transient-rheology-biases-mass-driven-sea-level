"""
Runs the full temporal record at twenty degrees only when scientific tests are explicitly selected.
"""

import pytest
import xarray as xr

from .pipeline_support import run_scientific_pipeline


@pytest.mark.mssa
def test_full_record_twenty_degree_pipeline() -> None:
    """
    Exercises four-centre DDK5 and DDK7+LE/M-SSA with pre-filter GIA correction.
    """

    output = run_scientific_pipeline("both", 20)
    assert len(list(output.glob("*.nc"))) == 9

    with xr.open_dataset(output / "ENSEMBLE_MSSA.nc", engine="scipy") as dataset:

        assert dataset.sizes["lat"] == 9 and dataset.sizes["lon"] == 18
        assert dataset.sizes["time"] >= 26
        assert dataset.attrs["gia_correction"] == "PELTIER, unsmoothed harmonics, before filtering"
