from __future__ import annotations

import datetime
import os
from typing import TYPE_CHECKING

import cartopy
import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ..config import cache_dir
from ..gmt_support import require_gmt
from ..utils import cmap2cpt_linear, large_cmap, narrow_cmap

cartopy.config["data_dir"] = os.path.join(cache_dir, "cartopy")

if TYPE_CHECKING:
    from .. import GRACECollectionGrid


def plot_map(
    grace_collection: GRACECollectionGrid,
    mtype: str = "",
    show: bool = False,
    filename: str = "",
    region: list[float] = [-180, 180, -90, 90],
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    engine: str = "cartopy",
) -> None:

    if engine == "pygmt":

        require_gmt()

    grid = xr.DataArray()
    unit = ""
    if mtype.lower() == "trend":
        grid = grace_collection.model()["trend"]
        if vmin is None or vmax is None:
            vmin = -5
            vmax = 5
        unit = "Equivalent Water Height variations [cm/yr]"

    elif mtype.lower() == "annual_amplitude":
        grid = grace_collection.model()["annual_amplitude"]
        if vmin is None or vmax is None:
            vmin = -20
            vmax = 20
        unit = "Equivalent Water Height [cm]"

    elif mtype.lower() == "half_annual_amplitude":
        grid = grace_collection.model()["half_annual_amplitude"]
        if vmin is None or vmax is None:
            vmin = -20
            vmax = 20
        unit = "Equivalent Water Height [cm]"

    else:
        date = None
        try:
            date = datetime.datetime.strptime(mtype, "%Y-%m-%d").date()
        except ValueError:
            pass
        if date is not None:
            grid = grace_collection[date].data
            if vmin is None or vmax is None:
                vmin = -30
                vmax = 30
            unit = "Equivalent Water Height [cm]"

    if vmin is not None and vmax is not None:
        if engine == "pygmt":
            _plot_map = _plot_map_pygmt
        else:
            _plot_map = _plot_map_cartopy

        _plot_map(
            grid=grid,
            show=show,
            filename=filename,
            region=region,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            unit=unit,
        )


def _plot_map_cartopy(
    grid: xr.DataArray,
    show: bool = False,
    filename: str | None = None,
    region: list[float] = [-180, 180, -90, 90],
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    unit: str = "EWH [cm/yr]",
) -> None:

    proj = ccrs.Robinson(central_longitude=0, globe=None, false_easting=None, false_northing=None)

    height, width = 4.5, 8

    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(2, 1, height_ratios=[20, 1], hspace=0.51, wspace=0)
    ax = fig.add_subplot(gs[0], projection=proj)
    ax_cbar = fig.add_subplot(gs[1])

    vals = grid.values
    lats = grid.lat.values
    lons = grid.lon.values

    [lon_min, lon_max, lat_min, lat_max] = region

    vals_ext = grid.sel(lon=slice(lon_min, lon_max), lat=slice(lat_max, lat_min)).values

    if vmin is not None and vmax is not None:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm = mpl.colors.CenteredNorm()

    ext_min, ext_max = False, False
    if vmin is not None:
        if np.nanmin(vals_ext) < vmin:
            ext_min = True
    if vmax is not None:
        if np.nanmax(vals_ext) > vmax:
            ext_max = True

    if ext_max and ext_min:
        extend = "both"
    elif ext_max:
        extend = "max"
    elif ext_min:
        extend = "min"
    else:
        extend = "neither"

    img = ax.pcolormesh(
        lons, lats, vals, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax
    )
    ax.set_extent(region, crs=ccrs.PlateCarree())

    cbar_label = unit

    plt.colorbar(
        img,
        cmap=cmap,
        label=cbar_label,
        orientation="horizontal",
        norm=norm,
        extend=extend,
        cax=ax_cbar,
    )

    ax.coastlines(resolution="50m", linewidth=0.3)
    ax.add_feature(
        cartopy.feature.NaturalEarthFeature(
            category="physical",
            name="rivers_lake_centerlines",
            scale="50m",
            facecolor="none",
            alpha=0.7,
        ),
        linestyle="-",
        edgecolor="k",
        alpha=0.75,
        linewidth=0.2,
    )
    ax.add_feature(
        cartopy.feature.NaturalEarthFeature(
            category="physical", name="lakes", scale="50m", facecolor="none", alpha=0.7
        ),
        linestyle="-",
        edgecolor="k",
        alpha=0.75,
        linewidth=0.2,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="grey",
        alpha=0.75,
        linestyle=":",
        rotate_labels=False,
    )

    if region == [-180, 180, -90, 90] or region == [0, 360, -90, 90]:
        gl.xlocator = mpl.ticker.FixedLocator([-180, -120, -45, 0, 45, 120, 180])
        gl.ylocator = mpl.ticker.FixedLocator([-90, -60, -30, 0, 30, 60, 90])

    if filename is not None:
        plt.savefig(filename, dpi=300)

    if show:
        plt.show()
    plt.close()


def _plot_map_pygmt(
    grid: xr.DataArray,
    show: bool = False,
    filename: str | None = None,
    region: list[float] = [-180, 180, -90, 90],
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    unit: str = "EWH [cm/yr]",
    smooth: bool = False,
):
    require_gmt()
    import pygmt

    if isinstance(cmap, mpl.colors.LinearSegmentedColormap):
        cmap = cmap2cpt_linear(cmap, vmin=vmin, vmax=vmax)
    elif isinstance(cmap, str):
        cmap = cmap2cpt_linear(mpl.colormaps.get_cmap(cmap), vmin=vmin, vmax=vmax)

    fig = pygmt.Figure()
    proj = "N0/8i"

    fig.basemap(frame="afg", region=region, projection=proj)

    if smooth:
        fig.grdimage(grid, cmap=cmap, verbose="q", dpi=300)
    else:
        fig.grdimage(grid, cmap=cmap, verbose="q")

    fig.coast(shorelines="1/0.5p")
    fig.coast(shorelines="2/0.35p")
    fig.coast(shorelines="3/0.2p")

    fig.colorbar(DJ="CB+h", frame="xaf+l{}".format(unit), cmap=cmap)

    if filename is not None:
        fig.savefig(filename)
    if show:
        fig.show()
