"""
Builds shared coastal exclusions while preserving the geographic land/ocean boundary.
"""

import importlib

import numpy as np
import xarray as xr

from .contracts import InputProvenance, RunSpec
from .inputs import verify_source

__all__ = ["coastal_ocean", "quadrature_inputs"]


def coastal_ocean(
    ocean: xr.DataArray,
    radius: float,
    buffer_km: float = 300,
    source: InputProvenance | None = None,
) -> xr.DataArray:
    """
    Buffers pinned coastlines in EPSG:3857, retaining spherical synthetic land-cell distances.
    """

    if not np.isfinite(buffer_km) or buffer_km < 0:

        raise ValueError("Coastal buffer must be finite and nonnegative.")

    if buffer_km == 0:

        return ocean.astype(bool)

    if source is not None:

        verify_source(source)
        geopandas = importlib.import_module("geopandas")
        geometry = geopandas.read_file(source.path)

        if geometry.crs is None or geometry.crs.to_epsg() != 4326:

            raise ValueError("Coastal geometry must use EPSG:4326.")

        longitude, latitude = np.meshgrid(ocean.lon.values, ocean.lat.values)
        points = geopandas.GeoSeries(
            geopandas.points_from_xy(longitude.ravel(), latitude.ravel()), crs=4326
        ).to_crs(3857)
        visible = ocean.values.astype(bool) & ~points.intersects(
            geometry.to_crs(3857).geometry.buffer(buffer_km * 1000).union_all()
        ).to_numpy().reshape(ocean.shape)
        return xr.DataArray(
            visible,
            dims=ocean.dims,
            coords=ocean.coords,
            attrs={"coastal_buffer_km": buffer_km, "coastal_buffer_crs": "EPSG:3857"},
        )

    longitude, latitude = np.meshgrid(ocean.lon.values, ocean.lat.values)

    coast = np.column_stack((longitude[~ocean.values], latitude[~ocean.values]))

    if len(coast) == 0:

        return ocean.astype(bool)

    def sphere(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """
        Maps spherical angular coordinates to unit Cartesian vectors.
        """

        lon, lat = np.deg2rad(lon), np.deg2rad(lat)
        return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    distance, _ = (
        importlib.import_module("scipy.spatial")
        .KDTree(sphere(coast[:, 0], coast[:, 1]))
        .query(sphere(longitude.ravel(), latitude.ravel()))
    )
    angle = 2 * np.arcsin(np.minimum(distance / 2, 1))
    visible = ocean.values.astype(bool) & (angle.reshape(ocean.shape) * radius >= buffer_km * 1000)
    return xr.DataArray(
        visible,
        dims=ocean.dims,
        coords=ocean.coords,
        attrs={"coastal_buffer_km": buffer_km},
    )


def quadrature_inputs(inputs: xr.Dataset, spec: RunSpec) -> xr.Dataset:
    """
    Selects the independent quadrature without interpolating geographic masks.
    """

    names = ["ocean", "cell_area_m2"]

    if "ocean_buffered" in inputs:

        names.append("ocean_buffered")

    grid = inputs[names]

    if grid.ocean.dims == ("quad_lat", "quad_lon"):

        grid = grid.rename(quad_lat="lat", quad_lon="lon")

    if not np.array_equal(
        grid.lat, spec.settings.spatial.quadrature_latitudes
    ) or not np.array_equal(grid.lon, spec.settings.spatial.quadrature_longitudes):

        raise ValueError("Prepared quadrature differs from RunSpec.")

    if "ocean_buffered" in grid:

        buffered = grid.ocean_buffered

        if buffered.dims != grid.ocean.dims or buffered.dtype != np.dtype(bool):

            raise ValueError("Prepared buffered ocean requires Boolean values on the mask grid.")

        if buffered.attrs.get("coastal_buffer_km") != 300 or np.any(
            buffered.values & ~grid.ocean.values
        ):

            raise ValueError("Prepared coastal exclusion differs from the 300 km ocean policy.")

        grid["ocean_buffered"] = buffered.assign_attrs(coastal_buffer_km=300)
        return grid

    source = next(
        (source for source in spec.inputs.sources if source.role == "spatial_geometry"), None
    )
    grid["ocean_buffered"] = coastal_ocean(
        grid.ocean,
        spec.inputs.selected_ewh_reference.earth_radius_m,
        300,
        source,
    )
    return grid
