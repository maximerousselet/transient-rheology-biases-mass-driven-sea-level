"""
Validates compact publication boundaries independently of the numerical consumers and v1 writer.
"""

import hashlib

import numpy as np

from .contracts import CompactRunResult, HistoryBatch, ResponseBatch, SpectralBatch, TimeAxis
from .spectral import FourierGeometry, SamplingPlan

__all__ = [
    "geometry_from_axis",
    "sampling_from_axis",
    "validate_spectral_batch",
    "validate_compact",
    "validate_history_batch",
    "validate_response_batch",
    "validate_compact_masks",
    "validate_compact_diagnostics",
    "validate_compact_normalization",
    "validate_compact_constraints",
    "validate_compact_observations",
    "validate_trial_mask",
]


def geometry_from_axis(axis: TimeAxis) -> FourierGeometry:
    """
    Adapts v1 time metadata explicitly, without relabelling its full spectra.
    """

    coordinates = axis.coordinates
    geometry = FourierGeometry(
        coordinates.sizes["time"],
        float(coordinates.attrs["time_step_seconds"]),
        float(coordinates.time.values[0]),
        axis.origin,
        int(coordinates.attrs["physical_forward_count"]),
        int(coordinates.attrs["bridge_intervals"]),
        (
            float(coordinates.attrs["plateau_start_seconds"]),
            float(coordinates.attrs["physical_end_seconds"]),
        ),
    )

    if not np.allclose(coordinates.time.values, geometry.seconds, rtol=0, atol=0):

        raise ValueError("Legacy time axis is not the declared uniform geometry.")

    return geometry


def sampling_from_axis(
    axis: TimeAxis, saved_only: bool = True, computational_mesh: bool = False
) -> SamplingPlan:
    """
    Selects observation mappings or exact computational nodes in the saved window.
    """

    coordinates = axis.coordinates

    if computational_mesh:

        geometry = geometry_from_axis(axis)
        seconds = geometry.seconds[: geometry.physical_forward_count - 1]
        dates = np.datetime64(geometry.origin, "s") + seconds.astype("timedelta64[s]")
        selected = (
            (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))
            if saved_only
            else np.ones(len(dates), dtype=bool)
        )
        result = SamplingPlan(
            dates[selected], np.flatnonzero(selected), np.zeros(np.count_nonzero(selected))
        )
        result.validate(geometry)
        return result

    dates = coordinates.observation.values
    selected = (dates >= np.datetime64("2003-01-01")) & (dates < np.datetime64("2023-01-01"))

    if not saved_only:

        selected = np.ones(len(dates), dtype=bool)

    result = SamplingPlan(
        dates[selected].copy(),
        coordinates.left_index.values[selected].copy(),
        coordinates.right_weight.values[selected].copy(),
    )
    result.validate(geometry_from_axis(axis))
    return result


def validate_spectral_batch(batch: SpectralBatch, geometry: FourierGeometry, modes: int) -> None:
    """
    Rejects mismatched absolute batch bounds, dtype, DC and nonfinite payloads.
    """

    if (
        not 0 <= batch.frequency_start < batch.frequency_stop <= geometry.sample_count // 2 + 1
        or not 0 <= batch.mode_start < batch.mode_stop <= modes
        or batch.values.shape
        != (
            batch.frequency_stop - batch.frequency_start,
            batch.mode_stop - batch.mode_start,
        )
        or batch.values.dtype != np.complex64
        or not np.isfinite(batch.values).all()
    ):

        raise ValueError("Invalid packed positive-frequency batch.")

    if batch.frequency_start == 0 and np.any(batch.values[0].imag != 0):

        raise ValueError("Spectral DC must be real.")


def validate_compact(result: CompactRunResult) -> None:
    """
    Rejects extended buffers or ambiguous references before a v2 product can be published.
    """

    result.sampling.validate(result.geometry)
    dates = result.sampling.dates
    required = ("history", "pole_tide", "reestimation", "degree_one", "leakage")

    if (
        result.spec.schema_version != 2
        or result.spec.packed_layout != "cs-square-v1"
        or tuple(stage.stage for stage in result.payload.stages) != required
        or len(set(stage.field for stage in result.payload.stages)) != 5
    ):

        raise ValueError("Compact results require schema 2 and five distinct stages.")

    if (
        np.any((dates < np.datetime64("2003-01-01")) | (dates >= np.datetime64("2023-01-01")))
        or dates.size == 0
    ):

        raise ValueError("Compact results require schema 2, five distinct stages and saved dates.")

    if (
        result.reference.convention != result.spec.scientific.convention
        or result.reference.ewh_reference.reference_frame
        != result.reference.convention.reference_frame
        or result.geometry.time_step_seconds
        != result.spec.scientific.settings.time.time_step_seconds
    ):

        raise ValueError(
            "Compact reference conventions and sampling must match the scientific spec."
        )

    fields = result.payload.fields
    limit = result.spec.scientific.settings.spatial.harmonic_limit
    required_fields = {stage.field for stage in result.payload.stages} | {
        "geoid",
        "obd",
        "residual",
    }

    if set(fields.data_vars) != required_fields or not np.array_equal(fields.date.values, dates):

        raise ValueError("Compact physical fields or their saved dates are incomplete.")

    for name, field in fields.data_vars.items():

        dimensions = (
            ("date", "point") if name == "residual" else ("date", "packed_row", "packed_col")
        )

        if (
            field.dims != dimensions
            or field.dtype != np.float32
            or not np.isfinite(field.values).all()
            or field.attrs.get("units") != "mm"
        ):

            raise ValueError("Physical fields require finite float32 dated values in mm.")

    for coordinate in ("packed_row", "packed_col"):

        if not np.array_equal(fields[coordinate].values, np.arange(limit + 1)):

            raise ValueError("Packed square coordinates must match the declared harmonic limit.")

    validate_compact_observations(result)

    for stage in result.payload.stages:

        if any(name not in result.payload.masks for name in stage.mask_names) or any(
            name not in result.payload.diagnostics for name in stage.diagnostic_names
        ):

            raise ValueError(
                "Compact stage references must resolve to shared masks and diagnostics."
            )

    validate_compact_normalization(result)
    validate_compact_masks(result)
    validate_compact_diagnostics(result)
    validate_compact_constraints(result)


def validate_history_batch(batch: HistoryBatch, geometry: FourierGeometry, modes: int) -> None:
    """
    Checks an owned complete-history mode batch and its small float64 slope accumulator.
    """

    if (
        not 0 <= batch.start < batch.stop <= modes
        or batch.values.shape != (geometry.sample_count, batch.stop - batch.start)
        or batch.values.dtype != np.float32
        or not np.isfinite(batch.values).all()
    ):

        raise ValueError("Invalid complete-history float32 mode batch.")

    slopes = batch.historical_trend_mm_per_year

    if (
        slopes.shape != (batch.stop - batch.start,)
        or slopes.dtype != np.float64
        or not np.isfinite(slopes).all()
    ):

        raise ValueError("Historical trend statistics must match the mode batch.")


def validate_response_batch(batch: ResponseBatch, frequencies: np.ndarray) -> None:
    """
    Requires selected and elastic complex responses on identical strictly positive coordinates.
    """

    if (
        frequencies.ndim != 1
        or frequencies.size == 0
        or not np.isfinite(frequencies).all()
        or not np.all(frequencies > 0)
        or not np.all(np.diff(frequencies) > 0)
    ):

        raise ValueError("Responses require increasing strictly positive frequencies.")

    for values, dimensions in (
        (batch.values, ("frequency", "degree", "boundary", "component")),
        (batch.elastic_values, ("degree", "boundary", "component")),
    ):

        if (
            values.dims != dimensions
            or values.dtype != np.complex64
            or not np.isfinite(values.values).all()
            or not np.array_equal(values.component.values, ["h", "l", "k"])
        ):

            raise ValueError("Response batches require complex64 h/l/k on their declared Hz slots.")

        if not np.array_equal(values.boundary.values, ["load", "shear", "potential"]):

            raise ValueError("Responses must retain load, shear and potential boundaries.")

        if not np.all(values.degree.values > 0) or not np.all(np.diff(values.degree.values) > 0):

            raise ValueError(
                "Response degrees must be positive and increasing; degree zero is bypassed."
            )

    if not np.array_equal(batch.values.frequency.values, frequencies):

        raise ValueError("Response frequencies must match the requested positive batch.")

    if not batch.values.degree.equals(batch.elastic_values.degree):

        raise ValueError("Selected and elastic response degrees must agree.")


def validate_compact_diagnostics(result: CompactRunResult) -> None:
    """
    Keeps required frequency-native rank/condition summaries separate from dated fields.
    """

    diagnostics = result.payload.diagnostics

    if not {"rank", "condition"} <= set(diagnostics.data_vars):

        raise ValueError("Compact diagnostics require rank and condition vectors.")

    if not np.array_equal(diagnostics.positive_frequency.values, result.geometry.frequencies[1:]):

        raise ValueError("Diagnostic frequencies must retain every strictly positive slot.")

    if any(diagnostics[name].dims != ("positive_frequency",) for name in ("rank", "condition")):

        raise ValueError("Rank and condition must cover every positive frequency.")

    budget = result.spec.scientific.settings.spatial.conditioning_relative_error_budget

    if np.any(diagnostics.condition.values * float(np.spacing(np.float32(1))) > budget):

        raise ValueError(
            "Single-precision conditioning exceeds the declared relative error budget."
        )

    for name, values in diagnostics.data_vars.items():

        if values.dims not in ((), ("positive_frequency",)) or not np.isfinite(values.values).all():

            raise ValueError(
                "Compact diagnostics must be finite scalars or positive-frequency vectors."
            )

        if name == "rank" and np.any(values.values != 4):

            raise ValueError("Degree-one solutions require rank four at every frequency.")

        if name == "condition" and np.any(values.values < 1):

            raise ValueError("Condition numbers must be at least one.")


def validate_compact_masks(result: CompactRunResult) -> None:
    """
    Checks fixed native-grid masks, selected residual point indices and producing trial metadata.
    """

    masks = result.payload.masks

    required = {"ocean", "degree_one", "leakage", "area"}

    if set(masks.data_vars) not in (required, required | {"ocean_buffered"}):

        raise ValueError("Compact masks require ocean, degree_one, leakage and native area.")

    for name, values in masks.data_vars.items():

        if values.dims != ("lat", "lon"):

            raise ValueError(
                "Compact masks and areas must retain the native latitude/longitude grid."
            )

        if name == "area":

            if (
                not np.isfinite(values.values).all()
                or np.any(values.values <= 0)
                or values.attrs.get("units") != "m2"
            ):

                raise ValueError("Native cell areas must be finite and positive.")

        elif values.dtype != bool:

            raise ValueError("Fixed masks must be Boolean.")

    if "ocean_buffered" in masks and bool((masks.ocean_buffered & ~masks.ocean).any()):

        raise ValueError("Buffered ocean must remain inside geographic ocean.")

    for name in ("degree_one", "leakage"):

        if "ocean_buffered" in masks and bool((masks[name] & ~masks.ocean_buffered).any()):

            raise ValueError("Scientific selection extends inside the coastal buffer.")

        validate_trial_mask(result, name)

    if result.normalization.steps:

        final = result.normalization.steps[-1]

        if (
            final.degree_one_mask_sha256 != masks.degree_one.attrs["sha256"]
            or final.leakage_mask_sha256 != masks.leakage.attrs["sha256"]
        ):

            raise ValueError("Accepted normalization mask hashes disagree with stored trial masks.")

    points = np.flatnonzero(masks.degree_one.values)

    if not np.array_equal(result.payload.fields.point.values, points):

        raise ValueError(
            "Residual points must index the selected degree-one ocean in native C order."
        )


def validate_compact_normalization(result: CompactRunResult) -> None:
    """
    Checks truthful convergence labels and permits explicitly capped nonconverged products.
    """

    report = result.normalization
    policy = result.spec.scientific.settings.normalization

    if (
        report.reason not in ("converged", "trial_limit")
        or report.converged != (report.reason == "converged")
        or not report.steps
        or len(report.steps) > policy.max_trials
        or not 0 < policy.tolerance_mm_per_year <= 0.001
    ):

        raise ValueError(
            "Compact normalization requires consistent convergence or trial-limit status."
        )

    measured = np.array([step.processed_trend_mm_per_year for step in report.steps])
    residuals = np.array([step.residual_mm_per_year for step in report.steps])
    denominators = np.array([step.denominator for step in report.steps])

    if not np.isfinite(report.target_mm_per_year) or report.target_mm_per_year == 0:

        raise ValueError("Normalization target must be finite and nonzero.")

    if not np.isfinite(measured).all() or not np.isfinite(denominators).all():

        raise ValueError("Normalization trials require finite trends and denominators.")

    if np.any(denominators <= 0) or [step.trial for step in report.steps] != list(
        range(1, len(report.steps) + 1)
    ):

        raise ValueError(
            "Normalization trials require positive denominators and consecutive indices."
        )

    if not np.array_equal(residuals, measured - report.target_mm_per_year):

        raise ValueError("Normalization residuals must equal measured minus target trends.")

    if report.converged != (abs(residuals[-1]) <= policy.tolerance_mm_per_year):

        raise ValueError(
            "Compact normalization convergence label disagrees with the scientific tolerance."
        )

    if not report.converged and (
        not 1 <= policy.max_trials <= 3
        or len(report.steps) != policy.max_trials
        or measured[-1] / report.target_mm_per_year <= 0
    ):

        raise ValueError("Nonconverged products require a valid completed trial cap.")


def validate_compact_constraints(result: CompactRunResult) -> None:
    """
    Retains original trend and join constraints plus an optional final native map.
    """

    constraints = result.payload.constraints

    if set(constraints.data_vars) != {"contemporary_trend", "join_offsets"}:

        raise ValueError("Compact constraints require original trend and join offsets.")

    for name, values in constraints.data_vars.items():

        units = "mm/year" if name == "contemporary_trend" else "mm"

        if (
            values.dims != ("packed_row", "packed_col")
            or values.dtype != np.float32
            or not np.isfinite(values.values).all()
            or values.attrs.get("units") != units
        ):

            raise ValueError(
                "Compact constraints must retain finite packed float32 values and units."
            )

    for coordinate in ("packed_row", "packed_col"):

        if not constraints[coordinate].equals(result.payload.fields[coordinate]):

            raise ValueError("Constraint packing must match compact physical fields.")

    grid = result.payload.native_grid

    if grid is not None:

        if grid.dims != ("date", "lat", "lon") or grid.dtype != np.float32:

            raise ValueError("Final native EWH grid must be dated float32 latitude/longitude data.")

        if not np.isfinite(grid.values).all():

            raise ValueError("Final native EWH grid must contain only finite values.")

        if not grid.date.equals(result.payload.fields.date) or grid.attrs.get("units") != "mm":

            raise ValueError("Final native grid dates or units disagree with compact fields.")

        for coordinate in ("lat", "lon"):

            if not grid[coordinate].equals(result.payload.masks[coordinate]):

                raise ValueError("Final native grid must match fixed mask coordinates.")


def validate_compact_observations(result: CompactRunResult) -> None:
    """
    Keeps original observation dates distinct from reconstructed output dates.
    """

    observations = result.payload.observations
    dates = observations.date.values

    if (
        set(observations.data_vars) != {"original", "interpolated"}
        or observations.original.dims != ("date", "packed_row", "packed_col")
        or observations.original.dtype != np.float32
        or observations.original.attrs.get("units") != "mm"
        or not np.isfinite(observations.original.values).all()
    ):

        raise ValueError("Original observations require packed float32 mm fields.")

    if (
        dates.size == 0
        or not np.issubdtype(dates.dtype, np.datetime64)
        or np.isnat(dates).any()
        or not np.all(np.diff(dates) > np.timedelta64(0, "s"))
        or np.any((dates < np.datetime64("2003-01-01")) | (dates >= np.datetime64("2023-01-01")))
    ):

        raise ValueError("Original observations require ordered dates within 2003–2022.")

    if (
        observations.interpolated.dims != ("date",)
        or observations.interpolated.dtype != bool
        or (
            result.spec.scientific.mode == "monthly"
            and not np.array_equal(dates, result.sampling.dates)
        )
    ):

        raise ValueError(
            "Original observations require ordered source dates and Boolean interpolation flags."
        )

    for coordinate in ("packed_row", "packed_col"):

        if not observations[coordinate].equals(result.payload.fields[coordinate]):

            raise ValueError("Original observation packing must match compact physical fields.")


def validate_trial_mask(result: CompactRunResult, name: str) -> None:
    """
    Checks one trial selection's immutable geography, provenance and Boolean-byte hash.
    """

    masks = result.payload.masks

    values = masks[name]

    if np.any(values.values & ~masks.ocean.values):

        raise ValueError("Trial selections must remain inside the fixed geographic ocean.")

    if (
        values.attrs.get("trial") not in (1, len(result.normalization.steps))
        or values.attrs.get("threshold_mm_per_year")
        != result.spec.scientific.settings.spatial.threshold_mm_per_year
        or values.attrs.get("producing_stage")
        != ("reestimation" if name == "degree_one" else "degree_one")
        or not isinstance(values.attrs.get("sha256"), str)
    ):

        raise ValueError("Trial masks require threshold, producing stage, trial and hash metadata.")

    digest = hashlib.sha256(np.ascontiguousarray(values.values).view(np.uint8)).hexdigest()

    if values.attrs["sha256"] != digest:

        raise ValueError("Trial mask hash differs from its Boolean bytes.")
