"""
Derives native-grid trends, geographic ocean means and correction audits from saved trial fields.
"""

import numpy as np
import xarray as xr

from .contracts import CompactPayload, CompactRunResult, InputProvenance
from .harmonics import ewh_stokes_factor, synthesise_packed
from .leakage import apply_packed_ddk, load_ddk_kernel
from .ocean import coastal_ocean
from .packing import batch_slices, mode_indices
from .pole_tide import reconstruction_reference_factor
from .products import digest_file, payload_digest
from .trends import compute_time_trend

__all__ = [
    "map_trends",
    "residual_trends",
    "residual_kernel",
    "degree_one_trend",
    "ocean_mean_series",
    "buffered_ocean",
    "correction_audit",
    "correction_panels",
    "comparison_key",
    "paired_results",
    "load_comparison_audit",
]

STAGES = ("history", "pole_tide", "reestimation", "degree_one", "leakage", "geoid", "obd")


def degree_one_trend(result: CompactRunResult, stage: str) -> xr.DataArray:
    """
    Isolates degree one before native synthesis from one retained pre/post-inversion stage.
    """

    if stage not in ("reestimation", "degree_one"):

        raise ValueError("Degree-one maps require the pre-inversion or solved stage.")

    field = result.payload.fields[stage].sel(date=slice("2003-01-01", "2022-12-31"))
    trend = compute_time_trend(field, time_dim="date").trend.values.reshape(-1)
    modes = mode_indices(result.payload.fields.sizes["packed_row"] - 1)
    values = synthesise_packed(
        np.where(modes[:, 1] == 1, trend, 0).astype(np.float32)[None],
        result.payload.masks.lat,
        result.payload.masks.lon,
        result.reference.convention,
        1,
    )[0]
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": result.payload.masks.lat, "lon": result.payload.masks.lon},
        attrs={"units": "mm yr-1", "stage": stage, "harmonic_support": "degree one only"},
    )


def map_trends(result: CompactRunResult, payload: CompactPayload) -> xr.Dataset:
    """
    Fits Gregorian 2003–2022 OLS in harmonic space and synthesizes on the original native grid.
    """

    fields = {}

    for name in STAGES:

        field = payload.fields[name].sel(date=slice("2003-01-01", "2022-12-31"))
        fields[name] = compute_time_trend(field, time_dim="date").trend

    side = payload.fields.sizes["packed_row"]
    modes = mode_indices(side - 1)
    selected = (modes[:, 1] == 2) & (modes[:, 2] == 1)
    factors = saved_reference_factors(result, side)
    reference_history = fields["history"].values.reshape(-1) * factors[modes[:, 1]]
    fields["pole_before"] = xr.DataArray(
        reference_history.reshape(side, side), dims=("packed_row", "packed_col")
    )
    difference = fields["pole_tide"].values.reshape(-1) - reference_history
    fields["pole_pattern"] = xr.DataArray(
        np.where(selected, difference, 0).reshape(side, side),
        dims=("packed_row", "packed_col"),
    )

    for name, before, after in (
        ("reestimation_increment", "pole_tide", "reestimation"),
        ("degree_one_increment", "reestimation", "degree_one"),
        ("leakage_increment", "degree_one", "leakage"),
    ):

        fields[name] = fields[after] - fields[before]

    trends = {}

    for name, field in fields.items():

        values = synthesise_packed(
            np.asarray(field.values, dtype=np.float32).reshape(1, -1),
            payload.masks.lat,
            payload.masks.lon,
            result.reference.convention,
            1,
        )[0]
        trends[name] = xr.DataArray(
            values,
            dims=("lat", "lon"),
            coords={"lat": payload.masks.lat, "lon": payload.masks.lon},
            attrs={"units": "mm yr-1"},
        )

    return xr.Dataset(trends)


def saved_reference_factors(result: CompactRunResult, side: int) -> np.ndarray:
    """
    Aligns saved histories using their producer's degree-one policy, including legacy removal.
    """

    spec = result.spec.scientific
    factors = reconstruction_reference_factor(
        spec,
        xr.DataArray(np.arange(side), dims="degree", coords={"degree": np.arange(side)}),
    ).values

    if result.payload.diagnostics.attrs.get("input_degree_one_policy") is None:

        source = spec.inputs.input_ewh_reference
        target = spec.inputs.selected_ewh_reference

        if source.reference_frame != target.reference_frame:

            factors[1] = 0

        else:

            factors[1] = (
                ewh_stokes_factor(target, xr.DataArray([1], dims="degree"))
                / ewh_stokes_factor(source, xr.DataArray([1], dims="degree"))
            ).item()

    return factors


def ocean_mean_series(result: CompactRunResult, payload: CompactPayload) -> xr.Dataset:
    """
    Integrates final load, geoid and upward bottom displacement over the full geographic ocean.
    """

    ocean = payload.masks.get("ocean_buffered", buffered_ocean(result, payload.masks.ocean, 300))
    weights = np.where(ocean.values, payload.masks.area.values, 0.0)
    weights /= weights.sum()
    series = {}

    for name, field_name in (("load", "leakage"), ("geoid", "geoid"), ("obd", "obd")):

        field = payload.fields[field_name].sel(date=slice("2003-01-01", "2022-12-31"))
        means = np.empty(field.sizes["date"], dtype=float)

        for block in batch_slices(len(means), 8):

            values = synthesise_packed(
                field.values[block].reshape(block.stop - block.start, -1),
                payload.masks.lat,
                payload.masks.lon,
                result.reference.convention,
                8,
            )
            means[block] = np.sum(values * weights, axis=(1, 2), dtype=np.float64)

        series[name] = xr.DataArray(
            means, dims="date", coords={"date": field.date}, attrs={"units": "mm"}
        )

    return xr.Dataset(series)


def buffered_ocean(result: CompactRunResult, ocean: xr.DataArray, buffer_km: float) -> xr.DataArray:
    """
    Excludes ocean centres near densified source coastlines for display, without changing geography.
    """

    if not np.isfinite(buffer_km) or buffer_km < 0:

        raise ValueError("Coastal display buffer must be finite and nonnegative.")

    if buffer_km == 0:

        return ocean.astype(bool)

    if (
        buffer_km == 300
        and "ocean_buffered" in result.payload.masks
        and result.payload.masks.lat.equals(ocean.lat)
        and result.payload.masks.lon.equals(ocean.lon)
    ):

        prepared, selected = xr.align(
            result.payload.masks.ocean_buffered, ocean.astype(bool), join="exact"
        )
        return (prepared & selected).rename(ocean.name)

    source = next(
        (
            source
            for source in result.spec.scientific.inputs.sources
            if source.role == "spatial_geometry"
        ),
        None,
    )
    return coastal_ocean(ocean, result.reference.ewh_reference.earth_radius_m, buffer_km, source)


def correction_audit(result: CompactRunResult) -> dict[str, float]:
    """
    Reports actual time-domain changes outside nominal pole/degree-one replacement harmonics.
    """

    payload = result.payload
    modes = mode_indices(payload.fields.sizes["packed_row"] - 1)
    audits = {}

    for before, after, name, allowed in (
        (
            "history",
            "pole_tide",
            "pole_outside_21_mm",
            (modes[:, 1] == 2) & (modes[:, 2] == 1),
        ),
        ("reestimation", "degree_one", "degree_one_outside_1_mm", modes[:, 1] == 1),
    ):

        difference = (payload.fields[after] - payload.fields[before]).values.reshape(-1, len(modes))
        audits[name] = float(np.max(np.abs(difference[:, ~allowed])))

    side = payload.fields.sizes["packed_row"]
    factors = saved_reference_factors(result, side)
    aligned = payload.fields.history.values.reshape(-1, len(modes)) * factors[modes[:, 1]]
    outside = ~((modes[:, 1] == 2) & (modes[:, 2] == 1))
    residual = payload.fields.pole_tide.values.reshape(aligned.shape) - aligned
    audits["pole_after_reference_alignment_outside_21_mm"] = float(
        np.max(np.abs(residual[:, outside]))
    )
    audits["degree_one_increment_21_mm"] = float(
        np.max(
            np.abs(
                (payload.fields.degree_one - payload.fields.reestimation).values.reshape(
                    -1, len(modes)
                )[:, (modes[:, 1] == 2) & (modes[:, 2] == 1)]
            )
        )
    )
    return audits


def correction_panels(
    trends: dict[str, xr.Dataset],
) -> dict[str, list[tuple[str, xr.DataArray]]]:
    """
    Builds adjacent corrections, aligning the pole input to its producer reference.
    """

    panels = {
        "correctionless": [("Correctionless load (anelastic trial)", trends["Anelastic"].history)]
    }
    panels["pole-replacement"] = [
        (f"{model}: {label}", fields[name])
        for model, fields in trends.items()
        for name, label in (
            ("pole_before", "Before (reference aligned)"),
            ("pole_pattern", "Replacement increment (2,1)"),
            ("pole_tide", "After"),
        )
    ]

    for name, before, after in (
        ("reestimation", "pole_tide", "reestimation"),
        ("degree-one", "reestimation", "degree_one"),
        ("leakage", "degree_one", "leakage"),
    ):

        panels[name] = [
            (f"{model}: {label}", field)
            for model, fields in trends.items()
            for label, field in (
                ("Before", fields[before]),
                ("After", fields[after]),
                ("After − before", fields[f"{after}_increment"]),
            )
        ]

    panels["leakage"] = [
        panel
        for index in range(2)
        for panel in (
            *panels["leakage"][3 * index : 3 * index + 3],
            (
                f"Anelastic − elastic: {('Before', 'After')[index]}",
                trends["Anelastic"][("degree_one", "leakage")[index]]
                - trends["Elastic"][("degree_one", "leakage")[index]],
            ),
        )
    ]

    panels["degree-one-side-products"] = [
        (f"{label}: {name}", field)
        for name in ("geoid", "obd")
        for label, field in (
            ("Elastic", trends["Elastic"][name]),
            ("Anelastic", trends["Anelastic"][name]),
            (
                "Anelastic − elastic",
                trends["Anelastic"][name] - trends["Elastic"][name],
            ),
        )
    ]
    return panels


def comparison_key(result: CompactRunResult) -> str:
    """
    Matches load hypotheses independently of their rheological response and final denominator.
    """

    spec = result.spec.scientific
    return payload_digest(
        (
            spec.mode,
            spec.settings.history,
            spec.settings.time,
            spec.settings.spatial,
            spec.convention,
            tuple(
                (source.role, source.sha256)
                for source in spec.inputs.sources
                if source.role
                in {
                    "contemporary",
                    "frederikse_csv",
                    "frederikse_ensemble",
                    "spatial_geometry",
                    "pole_c01",
                }
            ),
        )
    )


def paired_results(
    results: list[CompactRunResult],
) -> list[tuple[CompactRunResult, CompactRunResult]]:
    """
    Requires one matched elastic control per anelastic load hypothesis, never pairs by sorted order.
    """

    pairs = []

    for result in results:

        if result.spec.scientific.inputs.response.response.elastic:

            continue

        controls = [
            control
            for control in results
            if control.spec.scientific.inputs.response.response.elastic
            and comparison_key(control) == comparison_key(result)
            and control.spec.scientific.inputs.response.response.model.sha256
            == result.spec.scientific.inputs.response.elastic_reference.model.sha256
        ]

        if len(controls) != 1:

            raise ValueError(
                "Load figures require exactly one matched elastic control per hypothesis."
            )

        pairs.append((controls[0], result))

    if not pairs:

        raise ValueError(
            "Load comparison figures require an anelastic model and its elastic control."
        )

    return pairs


def load_comparison_audit(
    models: dict[str, CompactRunResult], trends: dict[str, xr.Dataset]
) -> dict[str, dict[str, float]]:
    """
    Records each stage audit and the shared-input correctionless trend agreement across models.
    """

    report = {name: correction_audit(result) for name, result in models.items()}
    report["Comparison"] = {
        "correctionless_difference_max_mm_per_year": float(
            np.max(np.abs(trends["Anelastic"].history.values - trends["Elastic"].history.values))
        )
    }
    return report


def residual_trends(result: CompactRunResult, kernel: xr.Dataset | None = None) -> xr.Dataset:
    """
    Recovers D from the selected ocean and forms raw, DDK2 and DDK2-without-21 residual trends.
    """

    fields = result.payload.fields.sel(date=slice("2003-01-01", "2022-12-31"))
    difference = fields.degree_one - fields.geoid + fields.obd
    trend = compute_time_trend(difference, time_dim="date").trend.values.reshape(1, -1)
    trend = np.asarray(trend, dtype=np.float32)
    trend[0, 0] = 0
    masks = result.payload.masks
    weights = np.where(masks.degree_one.values, masks.area.values, 0)
    weights = weights / weights.sum()
    raw = synthesise_packed(trend, masks.lat, masks.lon, result.reference.convention, 1)[0]
    uniform = -float(np.sum(raw * weights, dtype=np.float64))

    kernel = residual_kernel(result) if kernel is None else kernel

    filtered = apply_packed_ddk(trend, kernel, result.reference.ewh_reference, 1)
    modes = mode_indices(result.payload.fields.sizes["packed_row"] - 1)
    without = filtered.copy()
    without[:, (modes[:, 1] == 2) & (modes[:, 2] == 1)] = 0
    maps = {"raw": raw + uniform}

    for name, values in (("filtered", filtered), ("without_21", without)):

        maps[name] = (
            synthesise_packed(values, masks.lat, masks.lon, result.reference.convention, 1)[0]
            + uniform
        )

    return xr.Dataset(
        {
            name: xr.DataArray(
                values,
                dims=("lat", "lon"),
                coords={"lat": masks.lat, "lon": masks.lon},
                attrs={"units": "mm yr-1"},
            )
            for name, values in maps.items()
        },
        attrs={
            "uniform_trend_mm_per_year": uniform,
            "centering": "raw residual only, saved degree_one mask",
            "filter_sha256": str(kernel.attrs.get("sha256", "synthetic")),
        },
    )


def residual_kernel(result: CompactRunResult) -> xr.Dataset:
    """
    Reads checksum-verified DDK2 alongside the saved reconstruction kernel without reconstruction.
    """

    source = next(
        source for source in result.spec.scientific.inputs.sources if source.role == "ddk_kernel"
    )
    path = source.path.with_name("DDK2.ddk")
    provenance = InputProvenance(
        path, digest_file(path), path.stat().st_size, "ddk_kernel", "Pinned diagnostic DDK2", ()
    )
    return load_ddk_kernel(provenance, 2)
