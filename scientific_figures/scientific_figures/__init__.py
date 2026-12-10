"""
Provides reusable scientific figures and geographic EWH trend maps.
"""

from .maps import (
    ewh_colormap,
    plot_ewh_column_comparison,
    plot_ewh_reference_comparison,
    plot_ewh_trend,
    plot_ewh_trend_comparison,
)

__all__ = [
    "ewh_colormap",
    "plot_ewh_column_comparison",
    "plot_ewh_reference_comparison",
    "plot_ewh_trend",
    "plot_ewh_trend_comparison",
]
