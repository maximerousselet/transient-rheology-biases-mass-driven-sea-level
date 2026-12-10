"""
Draws supplied integrated tidal constraints and optional numerically calibrated linear curves.
"""

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes

__all__ = ["tidal_k2", "draw_tidal_comparison"]


def tidal_k2(
    period_years: np.ndarray, alpha: float = 0.26, *, elastic_k2: float, sensitivity: float
) -> np.ndarray:
    """
    Evaluates equations 8–9 with a caller-supplied numerically integrated elastic tangent.
    """

    frequency = 1 / (np.asarray(period_years) * 365.25 * 86400)
    transition = 3.09e-4
    ratio = (transition / frequency) ** alpha
    real = (2 / np.pi) * np.where(
        frequency >= transition,
        np.log(frequency),
        np.log(transition) + (1 - ratio) / alpha,
    )
    imaginary = np.where(frequency >= transition, 1, ratio)
    return elastic_k2 + sensitivity * (real + 1j * imaginary)


def draw_tidal_comparison(
    axes: Sequence[Axes],
    periods: np.ndarray,
    normalized_k2: np.ndarray | None = None,
    model_label: str = "Benjamin et al. (2006)",
    *,
    observations: np.ndarray | None = None,
    observation_elastic_k2: float = 1.0,
) -> None:
    """
    Adds the normalized model and published/derived estimates with signed imaginary errors.
    """

    if normalized_k2 is None:

        raise ValueError("Supply an integrated or numerically calibrated comparison curve.")

    values = np.asarray(normalized_k2)

    if values.shape != periods.shape or not np.isfinite(values).all():

        raise ValueError("Comparison Love numbers must be finite and match the period samples.")
    points = np.empty((0, 5)) if observations is None else np.asarray(observations, dtype=float)

    if points.ndim != 2 or points.shape[1] != 5 or not np.isfinite(points).all():

        raise ValueError("Observations must contain period, real, imaginary and two errors.")

    if observation_elastic_k2 <= 0:

        raise ValueError("Observation normalization must be positive.")

    labels = (("18.6 yr (ocean-corrected)", "^"), (r"$M_f$", "o"), (r"$M_m$", "s"))

    for axis, part in zip(axes, (np.real, np.imag), strict=True):

        axis.semilogx(
            periods,
            part(values),
            color="tab:green",
            linestyle="-.",
            label=model_label,
        )

        for row, (label, marker) in zip(points, labels[: len(points)], strict=True):

            axis.errorbar(
                row[0],
                row[1 if part is np.real else 2] / observation_elastic_k2,
                yerr=np.full((2, 1), row[3 if part is np.real else 4]) / observation_elastic_k2,
                fmt=marker,
                color="tab:green",
                markerfacecolor="white",
                capsize=3,
                label=label,
            )
