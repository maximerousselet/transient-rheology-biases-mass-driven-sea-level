"""
Computes read-only coarse-observation and prescribed coastal leakage acceptance diagnostics.
"""

import numpy as np
import xarray as xr

from .contracts import EwhReference, HarmonicConvention, StageDiagnostics, StageResult
from .harmonics import analyse_grid, cell_areas, select_ocean, synthesise_grid
from .leakage import apply_ddk, correct_leakage
from .trends import compute_time_trend

__all__ = [
    "twenty_degree_diagnostic",
    "grid_diagnostic",
    "coastal_leakage_diagnostic",
    "coastal_load",
    "disk_land_mask",
]


def grid_diagnostic(
    dataset: xr.Dataset,
    spacing_degrees: float = 1,
    harmonic_limit: int = 96,
    pipeline_smoke_test: bool = False,
) -> xr.Dataset:
    """
    Samples native EWH at declared global cell centres and fits only the 2003–2022 interval.
    """

    if dataset.ewh.dims != ("time", "lat", "lon") or dataset.ewh.attrs.get("units") != "mm":

        raise ValueError("Diagnostic requires Gregorian time, lat, lon EWH in mm.")

    if (
        not np.isfinite(spacing_degrees)
        or spacing_degrees <= 0
        or not np.isclose(180 / spacing_degrees, round(180 / spacing_degrees))
    ):

        raise ValueError("Diagnostic spacing must evenly divide 180 degrees.")

    retained = dataset.sel(time=dataset.time >= np.datetime64("2003-01-01"))
    retained = retained.sel(time=retained.time < np.datetime64("2023-01-01"))
    latitude = np.arange(90 - spacing_degrees / 2, -90, -spacing_degrees)
    longitude = np.arange(-180 + spacing_degrees / 2, 180, spacing_degrees)
    native = np.array_equal(dataset.lat.values, latitude) and np.array_equal(
        dataset.lon.values, longitude
    )

    if not native and not pipeline_smoke_test:

        raise ValueError("Numerical comparisons must preserve the native input grid.")

    if not native and (
        dataset.sizes["lat"] < latitude.size or dataset.sizes["lon"] < longitude.size
    ):

        raise ValueError("Pipeline checks may coarsen the input grid but must not refine it.")

    field = retained.ewh if native else retained.ewh.interp(lat=latitude, lon=longitude)

    if not np.isfinite(field.values).all():

        raise ValueError("Grid diagnostic contains missing or invalid EWH.")

    flags = retained.interpolated

    if flags.dims != ("time",) or not np.isin(flags.values, [0, 1]).all():

        raise ValueError("Interpolation flags must be zero/one on observation dates.")

    trend = compute_time_trend(field)
    area = cell_areas(field.lat, field.lon, 6371000)
    projected_field = trend.trend.expand_dims(time=[0.0]).transpose("time", "lat", "lon")
    projected_field.attrs = {"units": "mm"}
    harmonics = analyse_grid(
        projected_field, area, harmonic_limit, HarmonicConvention("diagnostic")
    )
    result = xr.Dataset(
        {"ewh": field, "interpolated": flags.astype(bool), "trend": trend.trend},
        attrs={
            **trend.attrs,
            "resampling": (
                "none; native input coordinates"
                if native
                else "bilinear coarsening for pipeline check"
            ),
            "validation_scope": (
                "pipeline check only; no numerical accuracy claim"
                if pipeline_smoke_test
                else "native-grid numerical diagnostic"
            ),
            "harmonic_limit": harmonic_limit,
            "projection_rank": harmonics.attrs["projection_rank"],
            "projection_condition": harmonics.attrs["projection_condition"],
            "trend_projection_rms_mm_per_year": harmonics.attrs["projection_rms_mm"],
            "scope": (
                "native-grid diagnostic; upstream filtering unchanged"
                if native
                else "coarse pipeline check; upstream filtering unchanged"
            ),
        },
    )
    result["trend_harmonics"] = harmonics.isel(time=0, drop=True)
    result.trend_harmonics.attrs["units"] = "mm yr-1"

    return result


def twenty_degree_diagnostic(dataset: xr.Dataset) -> xr.Dataset:
    """
    Runs a degree-eight, twenty-degree pipeline check without an accuracy claim.
    """

    return grid_diagnostic(dataset, 20, 8, pipeline_smoke_test=True)


def disk_land_mask(latitudes: xr.DataArray, longitudes: xr.DataArray) -> xr.DataArray:
    """
    Defines the approved 45-degree latitude/longitude-plane disk centred at 0 N, 90 W.
    """

    latitude, longitude = np.meshgrid(
        latitudes.values, (longitudes.values + 180) % 360 - 180, indexing="ij"
    )
    land = latitude**2 + (longitude + 90) ** 2 <= 45**2

    return xr.DataArray(
        land,
        dims=("lat", "lon"),
        coords={"lat": latitudes.values, "lon": longitudes.values},
        attrs={"geometry": "latitude^2 + (longitude+90)^2 <= 45^2; degrees"},
    )


def coastal_load(
    reference: EwhReference,
    spacing_degrees: float,
    harmonic_limit: int = 96,
    observation_spacing_degrees: float = 1,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Builds a disk load with identical observation and integration grid spacing.
    """

    if any(
        spacing <= 0
        or not np.isfinite(spacing)
        or not np.isclose(180 / spacing, round(180 / spacing))
        for spacing in (spacing_degrees, observation_spacing_degrees)
    ):

        raise ValueError("Coastal spacing must evenly divide 180 degrees.")

    if spacing_degrees != observation_spacing_degrees:

        raise ValueError("Leakage comparisons must use the unchanged observation grid.")

    lat = xr.DataArray(np.arange(90 - spacing_degrees / 2, -90, -spacing_degrees), dims="lat")
    lon = xr.DataArray(np.arange(-180 + spacing_degrees / 2, 180, spacing_degrees), dims="lon")
    area = cell_areas(lat, lon, reference.earth_radius_m)
    ocean = ~disk_land_mask(lat, lon)
    # Unit-year load increments make numerical mm differences equal to mm/year trends.
    truth = xr.where(ocean, 0.0, 10.0).expand_dims(time=[0.0]).transpose("time", "lat", "lon")
    truth.attrs = {"units": "mm"}
    source = analyse_grid(
        truth, area, harmonic_limit, HarmonicConvention(reference.reference_frame)
    )

    return source, area, ocean


def coastal_leakage_diagnostic(
    kernel: xr.Dataset,
    reference: EwhReference,
    spacing_degrees: float,
    harmonic_limit: int = 96,
    observation_spacing_degrees: float = 1,
) -> xr.Dataset:
    """
    Measures one-iteration recovery of a known 10 mm/year disk load.
    """

    source, area, ocean = coastal_load(
        reference, spacing_degrees, harmonic_limit, observation_spacing_degrees
    )
    stage = StageResult(
        "degree_one",
        apply_ddk(source, kernel, reference),
        StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
        HarmonicConvention(reference.reference_frame),
        reference,
        (),
    )
    observed_grid = synthesise_grid(stage.coefficients, area.lat, area.lon, stage.convention).isel(
        time=0, drop=True
    )
    selection = select_ocean(observed_grid.assign_attrs(units="mm yr-1"), ocean, area)
    corrected = correct_leakage(stage, selection, kernel)
    grids = xr.concat(
        [
            synthesise_grid(source, area.lat, area.lon, stage.convention),
            observed_grid.expand_dims(time=[0.0]),
            synthesise_grid(corrected.coefficients, area.lat, area.lon, stage.convention),
        ],
        dim=xr.IndexVariable("stage", ["unfiltered_truncated", "observed", "corrected"]),
    ).isel(time=0, drop=True)
    weights = area.where(ocean, 0) / area.where(ocean, 0).sum()
    result = xr.Dataset(
        {
            "ocean_mean_error": (grids * weights).sum(("lat", "lon")),
            "ocean_rms_error": np.sqrt((grids**2 * weights).sum(("lat", "lon"))),
            "ocean_mean_error_vs_unfiltered": (
                (grids - grids.sel(stage="unfiltered_truncated", drop=True)) * weights
            ).sum(("lat", "lon")),
            "selected_ocean_fraction": area.where(selection.leakage_selection, 0).sum()
            / area.where(ocean, 0).sum(),
        },
        attrs={
            "quadrature_spacing_degrees": spacing_degrees,
            "harmonic_limit": harmonic_limit,
            "observation_spacing_degrees": observation_spacing_degrees,
            "land_trend_mm_per_year": 10.0,
            "true_ocean_trend_mm_per_year": 0.0,
            "coast": "latitude^2 + (longitude+90)^2 <= 45^2; degrees; disk land",
            "metric": "area-weighted ocean error versus prescribed zero; descriptive diagnostic",
            "accuracy_acceptance": "no absolute accuracy threshold approved for this disk case",
            "ddk_level": kernel.attrs["level"],
            "ddk_sha256": kernel.attrs.get("sha256", "synthetic"),
            "reference_frame": reference.reference_frame,
            "mass_convention": stage.convention.mass_convention,
            "selection_sha256": selection.leakage_selection.attrs["sha256"],
            "scope": "synthetic sharp coast; truncation included; DDK7 approximates M-SSA",
        },
    )
    result.selected_ocean_fraction.attrs = {"units": "1"}
    result.ocean_mean_error.attrs = {"units": "mm yr-1"}
    result.ocean_rms_error.attrs = {"units": "mm yr-1"}
    result.ocean_mean_error_vs_unfiltered.attrs = {"units": "mm yr-1"}

    return result
