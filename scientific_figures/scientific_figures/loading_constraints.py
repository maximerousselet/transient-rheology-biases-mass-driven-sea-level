"""
Composes temporal reconstruction constraints and the native contemporary GRACE trend map.
"""

from collections.abc import Mapping

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.figure import Figure

from .maps import continuous_colorbar, draw_ewh_trend
from .rheology import FAMILY_COLORS

__all__ = [
    "plot_loading_constraints",
    "plot_extended_history",
    "plot_processing_centres",
]


def plot_processing_centres(trends: Mapping[str, xr.DataArray], reference: str = "CSR") -> Figure:
    """
    Shows the selected centre and native-grid differences with separate absolute/difference scales.
    """

    if reference not in trends or len(trends) < 2:

        raise ValueError("Centre comparison requires a reference and at least one other centre.")

    names = [name for name in (reference, "JPL", "GFZ", "MSSA") if name in trends]
    names = list(dict.fromkeys(names))
    names.extend(name for name in trends if name not in names)
    columns = min(2, len(names))
    rows = (len(names) + columns - 1) // columns
    figure = plt.figure(figsize=(6 * columns, 3.6 * rows), layout="constrained")

    for index, name in enumerate(names, 1):

        axis = figure.add_subplot(rows, columns, index, projection=ccrs.Robinson())

        if not isinstance(axis, GeoAxes):

            raise TypeError("Expected a Robinson geographic axis.")

        trend, baseline = xr.align(trends[name], trends[reference], join="exact")
        field = trend if name == reference else (trend - baseline).assign_attrs(units="mm yr-1")
        limit = 50 if name == reference else 10 if index == 4 else 5
        draw_ewh_trend(axis, field, limit, coastlines=True, interpolate=True)
        title = name if name == reference else f"{name} − {reference}"
        axis.set_title(f"{chr(64 + index)}. {title}", loc="left", fontweight="bold")
        colorbar = figure.colorbar(
            axis.collections[0],
            ax=axis,
            orientation="vertical",
            extend="both",
            fraction=0.035,
            pad=0.025,
        )
        colorbar.set_label("2003–2022 EWH trend (mm/yr)")
        continuous_colorbar(colorbar)

    return figure


def plot_loading_constraints(history: xr.Dataset, trend: xr.DataArray) -> Figure:
    """
    Uses one common 1900 baseline for mean and uncertainty, preserving the published envelope.
    """

    figure = plt.figure(figsize=(7, 8.5), layout="constrained")
    grid = figure.add_gridspec(2, 1, height_ratios=(0.55, 1), hspace=0.01)
    axis = figure.add_subplot(grid[0])
    values = history.history_mm - history.history_mm.sel(case="mean", year=1900)
    color = FAMILY_COLORS["Combined"]

    for segment, segment_color in (
        (values.sel(year=slice(None, 2018)), color),
        (values.sel(year=slice(2018, None)), "orange"),
    ):

        axis.fill_between(
            segment.year.values,
            segment.sel(case="lower"),
            segment.sel(case="upper"),
            color=segment_color,
            alpha=0.15,
        )
        axis.plot(segment.year.values, segment.sel(case="mean"), color=segment_color, linewidth=2)
    axis.set_xlabel("Time (yr)")
    axis.set_ylabel("Barystatic GMSL (mm)")
    axis.set_title("A. Temporal evolution of ocean mass", loc="left", fontweight="bold")
    axis.set_ylim(-25, 175)
    axis.set_yticks(range(0, 151, 50))
    axis.set_yticks(range(0, 176, 25), minor=True)
    axis.set_xticks(range(1900, 2021, 20))
    axis.set_xticks(range(1900, 2021, 10), minor=True)
    axis.tick_params(which="both", direction="inout")
    map_axis = figure.add_subplot(grid[1], projection=ccrs.Robinson())

    if not isinstance(map_axis, GeoAxes):

        raise TypeError("Expected a Robinson geographic axis.")

    draw_ewh_trend(map_axis, trend, 50, coastlines=True, interpolate=True)
    map_axis.set_title("B. Spatial distribution of surface loading", loc="left", fontweight="bold")
    colorbar = figure.colorbar(
        map_axis.collections[0],
        ax=map_axis,
        orientation="horizontal",
        extend="both",
        fraction=0.05,
        pad=0.025,
    )
    colorbar.set_label("GRACE/-FO 2003-2022 mass trends\n(mm of EWH/yr)")
    continuous_colorbar(colorbar)
    figure.canvas.draw()
    map_bounds = map_axis.get_tightbbox()

    if map_bounds is None:

        raise ValueError("Loading map has no rendered bounds.")

    gap = (
        axis.xaxis.label.get_window_extent().y0 - map_bounds.y1 - 0.18 * figure.dpi
    ) / figure.bbox.height
    figure.set_layout_engine(None)

    for panel in (map_axis, colorbar.ax):

        bounds = panel.get_position(original=panel is colorbar.ax)
        panel.set_position((bounds.x0, bounds.y0 + max(0, gap), bounds.width, bounds.height))

    return figure


def plot_extended_history(history: xr.DataArray) -> Figure:
    """
    Shows the supplied physical LIA history in millimetres without FFT or trial normalization.
    """

    figure, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    axis.plot(
        history.year.values,
        history.values,
        color=FAMILY_COLORS["Combined"],
        linewidth=2,
    )
    axis.set_xlabel("Calendar year")
    axis.set_ylabel("Prescribed load history (mm)")
    axis.set_title(
        f"Little Ice Age hypothesis: {history.attrs.get('case', 'selected')} reconstruction",
        loc="center",
        fontweight="bold",
    )
    axis.grid(alpha=0.2)
    return figure
