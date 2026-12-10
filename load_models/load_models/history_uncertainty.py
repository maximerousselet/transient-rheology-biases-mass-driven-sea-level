"""
Computes pointwise barystatic history bounds from the published weighted joint ensemble.
"""

import numpy as np
import xarray as xr

from .contracts import HistoryMethod

__all__ = ["ensemble_history_bounds", "weighted_history_quantiles"]


def weighted_history_quantiles(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Selects pointwise values nearest the weighted 5th/95th CDF levels, as in the authors' code.
    """

    bounds = np.empty((2, values.shape[1]), dtype=np.float64)

    for index in range(values.shape[1]):

        order = np.argsort(values[:, index])
        cdf = np.cumsum(weights[order])

        for bound, probability in enumerate((0.05, 0.95)):

            bounds[bound, index] = values[order[np.argmin(np.abs(cdf - probability))], index]

    return bounds


def ensemble_history_bounds(
    ensemble: xr.Dataset, method: HistoryMethod = "percentile"
) -> xr.Dataset:
    """
    Returns paper-reference history curves, retaining the ensemble spread under one common offset.
    """

    if method not in ("percentile", "sigma", "minmax"):

        raise ValueError("Ensemble histories require percentile, sigma or minmax selection.")

    if (
        "Barystatic" not in ensemble
        or "likelihood" not in ensemble.coords
        or "time" not in ensemble.coords
        or ensemble.Barystatic.dims != ("likelihood", "time")
        or ensemble.Barystatic.attrs.get("units") != "mm"
    ):

        raise ValueError("Require Barystatic in mm, likelihood weights and annual 1900–2018.")

    if not np.array_equal(ensemble.time.values, np.arange(1900, 2019)):

        raise ValueError("Ensemble requires annual years 1900–2018.")

    values = np.asarray(ensemble.Barystatic.values, dtype=np.float64)
    weights = np.asarray(ensemble.likelihood.values, dtype=np.float64)

    if (
        len(weights) < 2
        or not np.isfinite(values).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):

        raise ValueError(
            "Ensemble requires finite members and nonnegative weights with positive sum."
        )

    weights = weights / weights.sum()
    mean = weights @ values
    offset = float(mean[-17:].mean())
    values = values - offset
    mean = mean - offset
    sigma = np.sqrt(weights @ ((values - mean[None, :]) ** 2))

    if method == "percentile":

        lower, upper = weighted_history_quantiles(values, weights)

    elif method == "sigma":

        lower, upper = mean - sigma, mean + sigma

    else:

        lower, upper = values.min(axis=0), values.max(axis=0)

    return xr.Dataset(
        {
            "history_mm": (("case", "year"), np.stack((lower, mean, upper)), {"units": "mm"}),
            "sigma_mm": ("year", sigma, {"units": "mm"}),
        },
        coords={"case": ["lower", "mean", "upper"], "year": np.arange(1900, 2019)},
        attrs={
            "history_method": method,
            "reference_period": "2002–2018",
            "common_offset_subtracted_mm": offset,
            "uncertainty_scope": "pointwise histories, not fitted-trend bounds",
        },
    )
