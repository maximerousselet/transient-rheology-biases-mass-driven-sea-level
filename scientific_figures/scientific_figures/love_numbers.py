"""
Plots elastically normalized Love responses and load factors from certified period samples.
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from .modulus import phase_lag_years

__all__ = ["degree_response", "plot_degree_two_love", "plot_load_factor"]


def degree_response(
    response: xr.Dataset, degree: int, boundary: str
) -> tuple[np.ndarray, np.ndarray, complex]:
    """
    Selects k at one degree/forcing with its matched elastic value, ordered by period.
    """

    samples = response.response.where(response.degree == degree, drop=True).sel(
        boundary=boundary, component="k"
    )
    order = np.argsort(samples.period_years.values)
    elastic = complex(
        response.elastic.sel(elastic_degree=degree, boundary=boundary, component="k").item()
    )
    return samples.period_years.values[order], samples.values[order], elastic


def plot_degree_two_love(
    response: xr.Dataset, iers_periods: np.ndarray, iers_k2: np.ndarray, title: str
) -> Figure:
    """
    Shows real-minus-one and signed imaginary k2 ratios on logarithmic ordinates.
    """

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    for boundary, label in (("potential", r"$k_2/k_2^{el}$"), ("load", r"$k'_2/k_2^{\prime el}$")):

        periods, values, elastic = degree_response(response, 2, boundary)

        if elastic == 0:

            raise ValueError("Cannot normalize degree-two Love numbers by a zero elastic value.")

        normalized = values / elastic
        axes[0].semilogx(periods, normalized.real - 1, label=label)
        axes[1].semilogx(periods, normalized.imag, label=label)

    _, _, elastic = degree_response(response, 2, "potential")

    for axis, part, panel in zip(
        axes,
        (np.real(iers_k2 / elastic) - 1, np.imag(iers_k2 / elastic)),
        ("Real − 1", "Imaginary (signed)"),
        strict=True,
    ):

        axis.semilogx(iers_periods, part, "k.", label=r"IERS $k_2/k_2^{el}$", markersize=5)
        axis.set_yscale("symlog", linthresh=1e-8)
        axis.set_xlabel("Forcing period (Julian years)")
        axis.set_ylabel("Normalized Love number")
        axis.set_title(panel)
        axis.grid(alpha=0.2)
        axis.legend()

    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return figure


def plot_load_factor(response: xr.Dataset, degrees: tuple[int, ...], title: str) -> Figure:
    """
    Plots the load factor real part minus one and signed phase-equivalent lag.
    """

    available = set(response.degree.values.tolist()) & set(response.elastic_degree.values.tolist())
    selected = [degree for degree in dict.fromkeys(degrees) if degree in available]
    missing = [degree for degree in dict.fromkeys(degrees) if degree not in available]

    if not selected:

        raise ValueError("None of the selected Love-number degrees are available.")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    for degree in selected:

        periods, values, elastic = degree_response(response, degree, "load")

        if np.any(1 + values == 0) or 1 + elastic == 0:

            raise ValueError(f"Load factor or its phase is undefined for degree {degree}.")

        factor = (1 + elastic) / (1 + values)
        axes[0].semilogx(periods, factor.real - 1, label=f"n={degree}")
        axes[1].semilogx(periods, phase_lag_years(factor, periods), label=f"n={degree}")

    for axis in axes:

        axis.set_yscale("symlog", linthresh=1e-8)
        axis.set_xlabel("Forcing period (Julian years)")
        axis.grid(alpha=0.2)
        axis.legend()

    axes[0].set_ylabel(r"Real $[(1+k_n^{\prime el})/(1+k'_n)] - 1$")
    axes[1].set_ylabel("Phase lag (yr)")
    figure.suptitle(title)

    if missing:

        figure.text(0.5, 0.01, f"Unavailable degrees omitted: {missing}", ha="center")

    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    return figure
