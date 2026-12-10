"""
Draws EWH trends using Robinson projection and the supplied RGB palette.
"""

from collections.abc import Mapping
from importlib.resources import files

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy import config as cartopy_config
from cartopy.mpl.geoaxes import GeoAxes
from cartopy.util import add_cyclic_point
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colorbar import Colorbar
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.transforms import TransformedBbox

__all__ = [
    "add_trend_colorbar",
    "continuous_colorbar",
    "draw_ewh_trend",
    "ewh_colormap",
    "global_grid",
    "trend_grid",
    "geographic_ticks",
    "interpolated_grid",
    "plot_ewh_trend",
    "single_map_colorbar",
    "plot_ewh_trend_comparison",
    "plot_ewh_reference_comparison",
    "plot_ewh_column_comparison",
]


def ewh_colormap() -> ListedColormap:
    """
    Loads the user's exact 8-bit RGB samples from packaged text data.
    """

    resource = files("scientific_figures").joinpath("ewh_rgb.txt")

    with resource.open("r", encoding="utf-8") as stream:

        colors = np.loadtxt(stream, delimiter=",") / 255.0

    return ListedColormap(colors, name="ewh")


def plot_ewh_trend(
    trend: xr.DataArray,
    *,
    title: str = "Equivalent water height trend",
    limit: float | None = None,
    coastlines: bool = False,
    interpolate: bool = False,
) -> Figure:
    """
    Returns a Robinson map of a regular global lat/lon grid in mm/year, centred at zero.
    """

    figure = plt.figure(figsize=(11, 5.8), layout="constrained")
    axes = figure.add_subplot(1, 1, 1, projection=ccrs.Robinson())

    if not isinstance(axes, GeoAxes):

        raise TypeError("Expected a Cartopy geographic axes instance.")

    try:

        image = draw_ewh_trend(axes, trend, limit, coastlines, interpolate)

    except ValueError:

        plt.close(figure)
        raise
    axes.set_title(title)
    colorbar = single_map_colorbar(figure, axes, image)
    colorbar.set_label("EWH trend (mm/yr)")
    continuous_colorbar(colorbar)
    return figure


def single_map_colorbar(figure: Figure, axes: GeoAxes, image: QuadMesh) -> Colorbar:
    """
    Creates the shared horizontal scale beneath a single Robinson map.
    """

    colorbar = figure.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        shrink=0.42,
        pad=0.035,
        extend="both",
        extendfrac=0.05,
    )
    return colorbar


def plot_ewh_trend_comparison(
    differences: Mapping[str, xr.DataArray],
    *,
    title: str = "MSSA minus centre trend",
    limit: float = 50.0,
    coastlines: bool = False,
    interpolate: bool = False,
    colorbar_label: str = "EWH trend difference (mm/yr)",
) -> Figure:
    """
    Draws four labelled trend fields in a 2-by-2 layout with one shared colorbar.
    """

    if len(differences) != 4:

        raise ValueError("Exactly four trend fields are required.")

    figure = plt.figure(figsize=(14, 9.5))
    figure.subplots_adjust(left=0.06, right=0.99, bottom=0.15, top=0.91, wspace=0.1, hspace=0.18)
    panels: list[GeoAxes] = []

    for index, (label, trend) in enumerate(differences.items(), start=1):

        axes = figure.add_subplot(2, 2, index, projection=ccrs.Robinson())

        if not isinstance(axes, GeoAxes):

            raise TypeError("Expected a Cartopy geographic axes instance.")

        try:

            draw_ewh_trend(axes, trend, limit, coastlines, interpolate)

        except ValueError:

            plt.close(figure)
            raise
        axes.set_title(label)
        panels.append(axes)

    colorbar = figure.colorbar(
        panels[0].collections[0],
        cax=figure.add_axes((0.30, 0.085, 0.40, 0.023)),
        orientation="horizontal",
        extend="both",
        extendfrac=0.05,
    )
    colorbar.set_label(colorbar_label)
    continuous_colorbar(colorbar)
    figure.suptitle(title)
    return figure


def plot_ewh_reference_comparison(
    reference: xr.DataArray,
    differences: Mapping[str, xr.DataArray],
    *,
    title: str = "CSR and trend differences",
    limit: float = 10.0,
    coastlines: bool = False,
    interpolate: bool = False,
) -> Figure:
    """
    Draws CSR across both left rows at ±50 and four differences with a separate shared scale.
    """

    if len(differences) != 4:

        raise ValueError("Exactly four difference fields are required.")

    figure = plt.figure(figsize=(22, 8))
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=(2, 1, 1),
        left=0.04,
        right=0.99,
        bottom=0.17,
        top=0.9,
        wspace=0.16,
        hspace=0.18,
    )
    panels: list[GeoAxes] = []

    for index, (label, trend) in enumerate((("CSR DDK5", reference), *differences.items())):

        axes = figure.add_subplot(
            grid[:, 0] if index == 0 else grid[(index - 1) // 2, (index - 1) % 2 + 1],
            projection=ccrs.Robinson(),
        )

        if not isinstance(axes, GeoAxes):

            raise TypeError("Expected a Cartopy geographic axes instance.")

        try:

            draw_ewh_trend(axes, trend, 50.0 if index == 0 else limit, coastlines, interpolate)

        except ValueError:

            plt.close(figure)
            raise

        axes.set_title(label)
        panels.append(axes)

    for axes, cax, label in (
        (
            panels[0],
            panels[0].inset_axes((0.2, -0.16, 0.6, 0.05)),
            "CSR EWH trend (mm/yr)",
        ),
        (
            panels[1],
            figure.add_axes((0.62, 0.085, 0.29, 0.025)),
            "EWH trend difference (mm/yr)",
        ),
    ):

        colorbar = figure.colorbar(
            axes.collections[0],
            cax=cax,
            orientation="horizontal",
            extend="both",
            extendfrac=0.05,
        )
        colorbar.set_label(label)
        continuous_colorbar(colorbar)

    figure.suptitle(title)
    return figure


def plot_ewh_column_comparison(
    reference: xr.DataArray,
    mssa_difference: xr.DataArray,
    differences: Mapping[str, xr.DataArray],
    *,
    title: str = "CSR and trend differences",
    limit: float = 5.0,
    mssa_limit: float = 10.0,
    coastlines: bool = False,
    interpolate: bool = False,
) -> Figure:
    """
    Draws two large left panels and three right differences with three independent colorbars.
    """

    if len(differences) != 3:

        raise ValueError("Exactly three centre difference fields are required.")

    figure = plt.figure(figsize=(17, 15))
    grid = figure.add_gridspec(
        6,
        2,
        width_ratios=(1.45, 1),
        left=0.05,
        right=0.99,
        bottom=0.13,
        top=0.93,
        wspace=0.18,
        hspace=0.32,
    )
    panels: list[GeoAxes] = []

    for index, (label, trend) in enumerate(
        (
            ("CSR DDK5", reference),
            ("MSSA − CSR DDK5", mssa_difference),
            *differences.items(),
        )
    ):

        axes = figure.add_subplot(
            (
                grid[index * 3 : (index + 1) * 3, 0]
                if index < 2
                else grid[(index - 2) * 2 : (index - 1) * 2, 1]
            ),
            projection=ccrs.Robinson(),
        )

        if not isinstance(axes, GeoAxes):

            raise TypeError("Expected a Cartopy geographic axes instance.")

        try:

            draw_ewh_trend(
                axes,
                trend,
                50.0 if index == 0 else mssa_limit if index == 1 else limit,
                coastlines,
                interpolate,
            )

        except ValueError:

            plt.close(figure)
            raise

        axes.set_title(label)
        panels.append(axes)

    add_trend_colorbar(
        figure,
        panels[0],
        panels[0].inset_axes((0.2, -0.16, 0.6, 0.05)),
        "CSR EWH trend (mm/yr)",
    )
    add_trend_colorbar(
        figure,
        panels[1],
        panels[1].inset_axes((0.2, -0.16, 0.6, 0.05)),
        "MSSA − CSR trend (mm/yr)",
    )
    add_trend_colorbar(
        figure,
        panels[2],
        panels[4].inset_axes((0.1, -0.20, 0.8, 0.065)),
        "Centre − CSR trend (mm/yr)",
    )
    figure.suptitle(title)
    return figure


def add_trend_colorbar(figure: Figure, axes: GeoAxes, cax: Axes, label: str) -> None:
    """
    Adds a labelled continuous-fill horizontal colorbar for one map's normalization.
    """

    colorbar = figure.colorbar(
        axes.collections[0],
        cax=cax,
        orientation="horizontal",
        extend="both",
        extendfrac=0.05,
    )
    colorbar.set_label(label)
    continuous_colorbar(colorbar)


def draw_ewh_trend(
    axes: GeoAxes,
    trend: xr.DataArray,
    limit: float | None,
    coastlines: bool,
    interpolate: bool,
) -> QuadMesh:
    """
    Draws one validated global trend on an existing Robinson axes.
    """

    longitude, latitude, values = trend_grid(trend)

    scale = float(np.nanmax(np.abs(values))) or 1.0
    scale = scale if limit is None else limit

    if not np.isfinite(scale) or scale <= 0:

        raise ValueError("Color limit must be positive and finite.")

    if interpolate:

        longitude, latitude, values = interpolated_grid(longitude, latitude, values)

    cyclic, longitude = add_cyclic_point(values, coord=longitude)
    axes.set_global()
    image = axes.pcolormesh(
        longitude,
        latitude,
        cyclic,
        transform=ccrs.PlateCarree(),
        cmap=ewh_colormap(),
        vmin=-scale,
        vmax=scale,
        shading="auto",
        rasterized=True,
    )

    if coastlines:

        cartopy_config["pre_existing_data_dir"] = str(
            files("scientific_figures").joinpath("data/cartopy")
        )

        axes.coastlines(resolution="110m", linewidth=0.5)

    geographic_ticks(axes)
    return image


def continuous_colorbar(colorbar: Colorbar) -> None:
    """
    Draws an opaque gradient and saturation extensions along the colorbar orientation.
    """

    if colorbar.solids is not None:

        colorbar.solids.set_visible(False)

    for extension in colorbar.ax.patches:

        extension.set_visible(False)

    vertical = colorbar.orientation == "vertical"
    gradient = colorbar.cmap(np.clip(np.linspace(-0.05, 1.05, 2048), 0, 1))
    pixels = np.tile(gradient, (2, 1, 1))

    if vertical:

        pixels = pixels.transpose(1, 0, 2)

    fill = AxesImage(
        colorbar.ax,
        extent=(0, 1, -0.05, 1.05) if vertical else (-0.05, 1.05, 0, 1),
        transform=colorbar.ax.transAxes,
        origin="lower",
        interpolation="nearest",
        zorder=1,
    )
    fill.set_data(pixels)
    fill.set_clip_path(colorbar.outline)
    colorbar.ax.add_image(fill)
    fill.set_clip_box(
        TransformedBbox(colorbar.outline.get_path().get_extents(), colorbar.outline.get_transform())
    )


def global_grid(trend: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Validates and orders a regular global grid around the antimeridian.
    """

    normalized = trend.assign_coords(lon=(trend.lon + 180) % 360 - 180).sortby("lon")
    longitude = np.asarray(normalized.lon.values, dtype=float)
    latitude = np.asarray(normalized.lat.values, dtype=float)
    values = np.asarray(normalized.transpose("lat", "lon").values, dtype=float)

    if (
        longitude.size < 2
        or latitude.size < 2
        or not np.isfinite(longitude).all()
        or not np.isfinite(latitude).all()
    ):

        raise ValueError("Coordinates must be finite with strictly monotone latitude in [-90, 90].")

    if not (np.all(np.diff(latitude) > 0) or np.all(np.diff(latitude) < 0)) or np.any(
        np.abs(latitude) > 90
    ):

        raise ValueError("Latitude must be strictly monotone and within [-90, 90].")

    spacing = np.diff(longitude)

    if not np.allclose(spacing, spacing[0]) or not np.isclose(spacing[0] * longitude.size, 360):

        raise ValueError("Longitudes must be unique, regular, global, and omit the duplicate seam.")

    return longitude, latitude, values


def interpolated_grid(
    longitude: np.ndarray, latitude: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Linearly resamples a periodic field to 0.25 degrees for display, retaining missing cells.
    """

    field = xr.DataArray(
        np.concatenate((values[:, -1:], values, values[:, :1]), axis=1),
        dims=("lat", "lon"),
        coords={
            "lat": latitude,
            "lon": np.r_[longitude[-1] - 360, longitude, longitude[0] + 360],
        },
    ).sortby("lat")
    target_lon = np.arange(-180.0, 180.0, 0.25)
    target_lat = np.arange(-89.875, 90.0, 0.25)
    sampled = field.interp(
        lon=target_lon,
        lat=np.clip(target_lat, latitude.min(), latitude.max()),
        method="linear",
    )
    return target_lon, target_lat, np.asarray(sampled.values)


def geographic_ticks(axes: GeoAxes) -> None:
    """
    Labels the curved left boundary and straight bottom boundary without graticule lines.
    """

    for latitude, label in zip([-60, -30, 0, 30, 60], ["60°S", "30°S", "0°", "30°N", "60°N"]):

        position = axes.projection.transform_point(-180, latitude, ccrs.PlateCarree())
        axes.plot(
            *position,
            marker="_",
            markersize=6,
            markeredgewidth=0.8,
            color="black",
            linestyle="none",
            clip_on=False,
            transform=axes.transData,
        )
        axes.annotate(
            label,
            position,
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )

    for longitude, label in zip([-180, -90, 0, 90, 180], ["180°W", "90°W", "0°", "90°E", "180°E"]):

        position = axes.projection.transform_point(longitude, -90, ccrs.PlateCarree())
        axes.annotate(
            label,
            position,
            xytext=(0, -6),
            textcoords="offset points",
            ha="center",
            va="top",
        )


def trend_grid(trend: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Validates mm/year trend dimensions and values and returns a normalized global grid.
    """

    if set(trend.dims) != {"lat", "lon"} or trend.attrs.get("units") != "mm yr-1":

        raise ValueError("Trend must have lat/lon dimensions and units 'mm yr-1'.")

    longitude, latitude, values = global_grid(trend)

    if not np.isfinite(values).any() or np.isinf(values).any():

        raise ValueError("Trend must contain finite data and no infinities.")

    return longitude, latitude, values
