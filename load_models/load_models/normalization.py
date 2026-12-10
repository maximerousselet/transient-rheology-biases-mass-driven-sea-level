"""
Applies shared scalar normalization updates and stagnation guards without retaining fields.
"""

import sys
from dataclasses import replace

import numpy as np

from .contracts import NormalizationReport

__all__ = ["NormalizationFailure", "next_denominator", "stagnation_count"]


class NormalizationFailure(RuntimeError):
    """
    Retains every completed trial when normalization cannot produce an accepted result.
    """

    def __init__(self, report: NormalizationReport) -> None:

        self.report = report
        super().__init__(f"Historical normalization failed: {report.reason}.")


def next_denominator(report: NormalizationReport) -> float:
    """
    Applies the approved multiplicative denominator update with explicit invalid-ratio failure.
    """

    step = report.steps[-1]
    ratio = step.processed_trend_mm_per_year / report.target_mm_per_year
    denominator = step.denominator * ratio

    if not np.isfinite(ratio) or ratio <= 0 or not np.isfinite(denominator) or denominator <= 0:

        raise NormalizationFailure(replace(report, reason="invalid_ratio"))

    return denominator


def stagnation_count(
    report: NormalizationReport, previous: int, epsilon: float = sys.float_info.epsilon
) -> int:
    """
    Counts consecutive trials without residual improvement beyond floating-point roundoff.
    """

    if len(report.steps) < 2:

        return 0

    step = report.steps[-1]
    guard = (
        64
        * epsilon
        * max(1.0, abs(report.target_mm_per_year), abs(step.processed_trend_mm_per_year))
    )
    improvement = abs(report.steps[-2].residual_mm_per_year) - abs(step.residual_mm_per_year)
    return previous + 1 if improvement <= guard else 0
