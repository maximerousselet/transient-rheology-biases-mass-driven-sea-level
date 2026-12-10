"""
Draws paired ocean-mean load histories and masked Robinson correction-stage trend maps.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import cartopy.crs as ccrs
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.figure import Figure

from .maps import continuous_colorbar, draw_ewh_trend, global_grid, interpolated_grid

__all__ = [
    "LoadMapContext",
    "plot_degree_one_panels",
    "plot_fingerprint_panels",
    "ocean_mean_trend",
    "panel_scale_group",
    "panel_scales",
    "panel_mask",
    "smoothed_load_field",
    "draw_load_panel",
    "plot_load_panels",
    "plot_load_ocean_series",
]


@dataclass(frozen=True)
class LoadMapContext:
    """
    Shares native geography, display exclusion and the main load color limit.
    """

    ocean: xr.DataArray
    area: xr.DataArray
    display_ocean: xr.DataArray
    limit: float = 50
    buffer_km: float = 300
    inversion_masks: Mapping[str, xr.DataArray] | None = None


def ocean_mean_trend(field: xr.DataArray, ocean: xr.DataArray, area: xr.DataArray) -> float:
    """
    Integrates a native trend using the supplied ocean mask and native cell areas.
    """

    field, ocean, area = xr.align(field, ocean, area, join="exact")
    weights = np.where(ocean.values, area.values, 0)

    if weights.sum() <= 0 or not np.isfinite(field.values[ocean.values.astype(bool)]).all():

        raise ValueError("Ocean means require finite ocean data and positive geographic area.")

    return float(np.sum(np.where(ocean.values, field.values, 0) * weights) / weights.sum())


def draw_load_panel(
    figure: Figure,
    layout: tuple[int, int, int],
    panel: tuple[str, xr.DataArray],
    context: LoadMapContext,
) -> GeoAxes:
    """
    Draws a smoothed display panel with its native-grid scientific ocean mean.
    """

    axis = figure.add_subplot(*layout, projection=ccrs.Robinson())

    if not isinstance(axis, GeoAxes):

        raise TypeError("Expected Robinson geographic axes.")

    label, field = panel
    field, visible = xr.align(field, panel_mask(label, context, True), join="exact")
    masked = smoothed_load_field(field, visible)
    axis.set_facecolor("lightgray")
    draw_ewh_trend(axis, masked, context.limit, coastlines=True, interpolate=False)
    axis.contourf(
        visible.lon.values,
        visible.lat.values,
        (~visible.astype(bool)).values.astype(float),
        levels=[0.5, 1.5],
        colors=["lightgray"],
        transform=ccrs.PlateCarree(),
        zorder=1.1,
    )

    if "residual" in label:

        axis.set_title(label, fontsize=10, loc="left", fontweight="bold")
        return axis

    mean = ocean_mean_trend(field, panel_mask(label, context, False), context.area)

    if label.startswith("Elastic:") and abs(mean) < 1e-6:

        mean = 0.0

    axis.set_title(
        f"{label}\nOcean mean: {mean:.4g} mm/yr",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )
    return axis


def plot_load_panels(
    panels: Sequence[tuple[str, xr.DataArray]],
    rows: int,
    context: LoadMapContext,
    title: str,
) -> Figure:
    """
    Uses the existing Robinson renderer and exact palette, masking land and the coastal buffer.
    """

    if not panels or rows < 1 or rows > len(panels):

        raise ValueError("Require nonempty panels and between one and panel-count rows.")

    columns = (len(panels) + rows - 1) // rows
    figure = plt.figure(figsize=(6 * columns, 3.6 * rows + 1.2), layout="constrained")
    groups: dict[tuple[str, float], list[GeoAxes]] = {}
    scales = panel_scales(panels, context)

    for index, panel in enumerate(panels, 1):

        category = panel_scale_group(panel[0])
        scale = scales[category]
        axis = draw_load_panel(figure, (rows, columns, index), panel, replace(context, limit=scale))
        groups.setdefault((category, scale), []).append(axis)

    figure.set_layout_engine("constrained", rect=(0, 0.12, 1, 0.88), hspace=0.15)

    for index, ((category, scale), axes) in enumerate(groups.items()):

        colorbar = figure.colorbar(
            axes[0].collections[0],
            cax=figure.add_axes(
                (
                    0.91 if title == "Figure S7" else 0.08 + index * 0.9 / len(groups),
                    (0.60 if index == 0 else 0.23) if title == "Figure S7" else 0.06,
                    0.014 if title == "Figure S7" else 0.8 / len(groups) - 0.03,
                    0.17 if title == "Figure S7" else 0.032,
                )
            ),
            orientation="vertical" if title == "Figure S7" else "horizontal",
            extend="both",
            extendfrac=0.05,
        )
        colorbar.set_label(
            (
                f"{category}\n2003–2022 trend (mm/yr)"
                if len(groups) > 2
                else f"{category}: 2003–2022 trend (mm/yr), ±{scale:g}"
            ),
            fontsize=9 if len(groups) > 2 else 10,
        )
        continuous_colorbar(colorbar)

    figure.suptitle(
        f"{title}\n"
        + (
            ""
            if all("residual" in label for label, _ in panels)
            else "Buffered ocean means (before display masking); "
        )
        + f"{context.buffer_km:g} km display exclusion.",
        fontsize=12,
    )
    return figure


def plot_load_ocean_series(series: Mapping[str, xr.Dataset]) -> Figure:
    """
    Shows final-trial ocean mean load, geoid and upward seabed displacement in millimetres.
    """

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for axis, name, label in zip(
        axes,
        ("load", "geoid", "obd"),
        (
            "Final load",
            "Geoid-related term",
            "Ocean bottom deformation (upward positive)",
        ),
        strict=True,
    ):

        for model, fields in series.items():

            axis.plot(fields.date.values, fields[name].values, label=model)

        axis.set_title(label, loc="left", fontweight="bold")
        axis.set_ylabel("Ocean mean (mm)")
        axis.grid(alpha=0.2)
        axis.legend()

    axes[-1].set_xlim(np.datetime64("2003-01-01"), np.datetime64("2023-01-01"))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Calendar year")
    figure.suptitle("Final normalization trials: 300 km buffered ocean means, 2003–2022")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return figure


def panel_scale_group(label: str) -> str:
    """
    Keeps comparable terms together while separating differences, isolated modes and side products.
    """

    if "residual" in label:

        return "inversion residual"

    for term, category in (
        ("geoid", "geoid"),
        ("obd", "obd"),
        ("isolated degree one", "degree-one"),
    ):

        if term in label:

            return (
                f"{category} difference"
                if "−" in label
                else f"{category} {'pattern' if category == 'degree-one' else 'side products'}"
            )

    if "−" in label.split(":", 1)[0]:

        return "model difference"

    if "−" in label:

        return "difference"

    if any(word in label for word in ("increment", "isolated")):

        return "isolated pattern"

    return "load"


def panel_scales(
    panels: Sequence[tuple[str, xr.DataArray]], context: LoadMapContext
) -> dict[str, float]:
    """
    Selects group scales using native visible-ocean 98th percentiles.
    """

    amplitudes: dict[str, float] = {}

    for label, field in panels:

        category = panel_scale_group(label)
        amplitude = float(
            np.nanpercentile(np.abs(field.where(panel_mask(label, context, True))), 98)
        )
        amplitudes[category] = max(amplitudes.get(category, 0), amplitude)

    scales = {"load": context.limit}

    for category, amplitude in amplitudes.items():

        if category == "load":

            continue

        if category == "inversion residual":

            scales[category] = 10
            continue

        amplitude = max(amplitude, 1e-12)
        candidates = np.array([context.limit / factor for factor in (5, 10, 20)])

        if category.startswith(("geoid", "obd", "degree-one")) or category == "isolated pattern":

            candidates = 10 ** np.ceil(np.log10(amplitude)) * np.array([0.2, 0.5, 1])

        scales[category] = float(candidates[np.argmin(np.abs(np.log(amplitude / candidates)))])

    return scales


def smoothed_load_field(field: xr.DataArray, visible: xr.DataArray) -> xr.DataArray:
    """
    Interpolates finite native values before applying the interpolated display mask.
    """

    longitude, latitude, values = global_grid(field)
    longitude, latitude, values = interpolated_grid(longitude, latitude, values)
    mask_lon, mask_lat, mask_values = global_grid(
        visible.astype(float).assign_attrs(units="mm yr-1")
    )
    unused_lon, unused_lat, mask = interpolated_grid(mask_lon, mask_lat, mask_values)
    return xr.DataArray(
        np.where(mask >= 0.5, values, np.nan),
        dims=("lat", "lon"),
        coords={"lat": latitude, "lon": longitude},
        attrs={"units": "mm yr-1"},
    )


def panel_mask(label: str, context: LoadMapContext, display: bool) -> xr.DataArray:
    """
    Keeps means on the common ocean domain and applies inversion selections only for display.
    """

    mask = context.display_ocean if display else context.ocean

    if not display or context.inversion_masks is None:

        return mask

    selections = [
        selection
        for model, selection in context.inversion_masks.items()
        if model.casefold() in label.split(":", 1)[0].casefold().split(" − ")
    ]

    if not selections:

        raise ValueError("Inversion panels must identify their model or model difference.")

    for selection in selections:

        mask, selection = xr.align(mask, selection, join="exact")
        mask = mask & selection.astype(bool)

    return mask


def plot_fingerprint_panels(
    panels: Sequence[tuple[str, xr.DataArray]], context: LoadMapContext
) -> Figure:
    """
    Shares a vertical ±1 scale for fingerprint terms and separates the two bottom differences.
    """

    if len(panels) != 6:

        raise ValueError("Fingerprint composition requires six ordered panels.")

    figure = plt.figure(figsize=(12, 11))
    scales = panel_scales(panels, context)

    for index, panel in enumerate(panels, 1):

        limit = 1.0 if index <= 4 else scales[panel_scale_group(panel[0])]
        axis = draw_load_panel(figure, (3, 2, index), panel, replace(context, limit=limit))
        axis.set_title(
            axis.get_title(loc="left").replace("obd", "vertical displacement"),
            fontsize=10,
            loc="left",
            fontweight="bold",
        )

    figure.subplots_adjust(left=0.035, right=0.98, bottom=0.12, top=0.93, wspace=0.15, hspace=0.28)
    axes = figure.axes[:6]

    for axis, bounds, orientation, label in (
        (
            axes[0],
            (
                0.489,
                (axes[0].get_position().y1 + axes[2].get_position().y0) / 2 - 0.145,
                0.012,
                0.29,
            ),
            "vertical",
            "A–D (mm/yr)",
        ),
        (axes[4], (0.09, 0.07, 0.32, 0.018), "horizontal", "E: Geoid difference (mm/yr)"),
        (
            axes[5],
            (0.59, 0.07, 0.32, 0.018),
            "horizontal",
            "F: Vertical displacement difference (mm/yr)",
        ),
    ):

        colorbar = figure.colorbar(
            axis.collections[0],
            cax=figure.add_axes(bounds),
            orientation=orientation,
            extend="both",
        )
        colorbar.set_label(label, fontsize=9)
        colorbar.ax.tick_params(labelsize=8)

        if orientation == "vertical":

            colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
            colorbar.ax.yaxis.set_ticks_position("left")
            colorbar.set_label("")
            colorbar.ax.set_title(label, fontsize=9, pad=8)
        continuous_colorbar(colorbar)

    return figure


def plot_degree_one_panels(
    panels: Sequence[tuple[str, xr.DataArray]], context: LoadMapContext
) -> Figure:
    """
    Places initial/elastic/anelastic degree one left and their two differences right.
    """

    if len(panels) != 5:

        raise ValueError("Degree-one composition requires five ordered panels.")

    figure = plt.figure(figsize=(13, 10))
    groups: dict[float, list[GeoAxes]] = {5.0: [], 1.0: []}
    titles = (
        "A. Initial degree one",
        "B. Elastic inversion",
        "C. Anelastic inversion",
        "D. B - A",
        "E. C - B",
    )

    for index, (panel, position, title) in enumerate(
        zip(panels, (1, 3, 5, 2, 4), titles, strict=True)
    ):

        limit = 5.0 if index < 3 else 1.0
        axis = draw_load_panel(figure, (3, 2, position), panel, replace(context, limit=limit))
        mean = ocean_mean_trend(panel[1], context.ocean, context.area)
        axis.set_title(
            f"{title}\nOcean mean: {mean:.3f} mm/yr",
            fontsize=10,
            loc="left",
            fontweight="bold",
        )
        groups[limit].append(axis)

    figure.subplots_adjust(left=0.13, right=0.87, bottom=0.04, top=0.97, wspace=0.18, hspace=0.2)

    for axis, center in zip(groups[1.0], (0.66, 0.34), strict=True):

        axis.set_position(
            axis.get_position().translated(
                0, center - axis.get_position().y0 - axis.get_position().height / 2
            )
        )

    for index, (limit, axes) in enumerate(groups.items()):

        colorbar = figure.colorbar(
            axes[0].collections[0],
            cax=figure.add_axes((0.035 if index == 0 else 0.92, 0.34, 0.018, 0.32)),
            orientation="vertical",
            extend="both",
        )

        if index == 0:

            colorbar.ax.yaxis.set_ticks_position("left")
            colorbar.ax.yaxis.set_label_position("left")

        colorbar.set_ticks(np.linspace(-limit, limit, 5).tolist())
        colorbar.set_label(f"{'A–C' if index == 0 else 'D–E'}: 2003–2022 degree-one trend (mm/yr)")
        continuous_colorbar(colorbar)

    return figure
