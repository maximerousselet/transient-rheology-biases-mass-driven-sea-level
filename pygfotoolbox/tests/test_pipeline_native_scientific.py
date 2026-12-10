"""
Exercises all centres for two epochs on the native one-degree grid as an opt-in scientific test.
"""

import pytest
import xarray as xr

from .pipeline_support import run_scientific_pipeline


def test_two_epoch_native_pipeline() -> None:
    """
    Checks actual inputs and the GIA-before-DDK5 workflow without replacing old products.
    """

    output = run_scientific_pipeline("ddk5", 1, months=2)

    for centre in ("CSR", "GFZ", "JPL", "ITSG"):

        with xr.open_dataset(output / f"{centre}_DDK5.nc", engine="scipy") as dataset:

            assert dataset.ewh.shape == (2, 180, 360)
            assert (
                dataset.attrs["gia_correction"] == "PELTIER, unsmoothed harmonics, before filtering"
            )


@pytest.mark.mssa
def test_bounded_mssa_pipeline() -> None:
    """
    Checks the M-SSA-only command and propagation of pre-filter GIA on a bounded record.
    """

    output = run_scientific_pipeline("mssa", 30, months=26)
    assert len(list(output.glob("*.nc"))) == 5

    with xr.open_dataset(output / "ENSEMBLE_MSSA.nc", engine="scipy") as dataset:

        assert dataset.sizes["lat"] == 6 and dataset.sizes["lon"] == 12
        assert dataset.sizes["time"] >= 26
        assert dataset.attrs["gia_correction"] == "PELTIER, unsmoothed harmonics, before filtering"
