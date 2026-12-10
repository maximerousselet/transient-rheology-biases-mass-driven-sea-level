"""
Regenerates the history review table from the checksum-pinned bundled ensemble.
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from load_models.history_uncertainty import ensemble_history_bounds
from load_models.inputs import bundled_ensemble, verify_source


def main() -> None:
    """
    Writes the seven review columns to an explicitly selected CSV path.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="CSV to create or replace.")
    output = parser.parse_args().output
    source = bundled_ensemble()
    verify_source(source)

    with xr.open_dataset(source.path) as ensemble:

        bounds = ensemble_history_bounds(ensemble)

    mean = bounds.history_mm.sel(case="mean").values
    sigma = bounds.sigma_mm.values
    table = np.column_stack(
        (
            bounds.year.values,
            mean,
            bounds.history_mm.sel(case="lower").values,
            bounds.history_mm.sel(case="upper").values,
            sigma,
            mean - sigma,
            mean + sigma,
        )
    )
    np.savetxt(
        output,
        table,
        delimiter=",",
        fmt=["%d"] + ["%.12g"] * 6,
        header=(
            "year,weighted_mean_mm,p05_mm,p95_mm,sigma_mm," "mean_minus_sigma_mm,mean_plus_sigma_mm"
        ),
        comments="",
    )


if __name__ == "__main__":

    main()
