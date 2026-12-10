"""
Carries version-one reconstruction payloads without performing scientific processing or I/O.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from .spectral import FourierGeometry, SamplingPlan

HistoryMethod = Literal["percentile", "sigma", "minmax", "conservative"]
MassConvention = Literal["preserve", "zero"]
LoadMode = Literal["trend", "monthly"]
StageName = Literal["history", "pole_tide", "reestimation", "degree_one", "leakage"]

__all__ = [
    "validate_normalization",
    "HistoryMethod",
    "MassConvention",
    "LoadMode",
    "StageName",
    "InputProvenance",
    "HarmonicConvention",
    "EwhReference",
    "ResponseSource",
    "ModelSelection",
    "NormalizationPolicy",
    "HistoryPolicy",
    "TimePolicy",
    "SpatialPolicy",
    "ReconstructionSettings",
    "RunInputs",
    "RunSpec",
    "TimeAxis",
    "HistoryConstraints",
    "LoadHistory",
    "LoveNumberResponse",
    "StageDiagnostics",
    "StageResult",
    "NormalizationStep",
    "NormalizationReport",
    "RunResult",
    "validate_harmonics",
    "FourierGeometry",
    "SamplingPlan",
    "BatchPolicy",
    "HistoryBatch",
    "ResponseBatch",
    "SpectralBatch",
    "CompactRunSpec",
    "CompactStage",
    "CompactRunResult",
    "OceanMeanTrendResult",
    "CompactReference",
    "CompactPayload",
]


@dataclass(frozen=True)
class InputProvenance:
    """
    Identifies immutable input bytes and their scientific interpretation.
    """

    path: Path
    sha256: str
    size_bytes: int
    role: str
    citation: str
    transformations: tuple[str, ...]


@dataclass(frozen=True)
class HarmonicConvention:
    """
    Declares real four-pi harmonics without Condon-Shortley phase and an explicit frame.
    """

    reference_frame: str
    mass_convention: MassConvention = "preserve"
    normalization: Literal["4pi"] = "4pi"
    condon_shortley_phase: Literal[False] = False
    longitude_direction: Literal["east"] = "east"


@dataclass(frozen=True)
class EwhReference:
    """
    Retains the load-potential reference and constants used for Stokes/EWH conversion.
    """

    load_potential: xr.DataArray
    earth_radius_m: float
    earth_density_kg_m3: float
    water_density_kg_m3: float
    provenance: InputProvenance
    reference_frame: str


@dataclass(frozen=True)
class ResponseSource:
    """
    Pairs response bytes with exact degree-specific periods and association evidence.
    """

    model: InputProvenance
    period_table: InputProvenance
    association_evidence: str
    elastic: bool


@dataclass(frozen=True)
class ModelSelection:
    """
    Selects the rheological response and its independently identified elastic reference.
    """

    response: ResponseSource
    elastic_reference: ResponseSource
    reference_frame: str


@dataclass(frozen=True)
class NormalizationPolicy:
    """
    Separates the scientific residual requirement from numerical termination guards.
    """

    tolerance_mm_per_year: float = 0.001
    max_trials: int = 3
    stagnation_trials: int = 5


@dataclass(frozen=True)
class HistoryPolicy:
    """
    Selects pointwise history bounds and LIA; a None method preserves legacy metadata only.
    """

    history_case: Literal["mean", "lower", "upper"]
    lia_start_year: float | None
    lia_end_year: float | None
    lia_amplitude_mm: float
    history_method: HistoryMethod | None = "percentile"


@dataclass(frozen=True)
class TimePolicy:
    """
    Declares physical sampling and effective prehistory/bridge construction.
    """

    time_step_seconds: float
    plateau_start_year: float = -500.0
    bridge_years: float = 50.0
    pole_prehistory: Literal["hold_first"] = "hold_first"


@dataclass(frozen=True)
class SpatialPolicy:
    """
    Separates observation truncation, quadrature and an explicit conditioning budget.
    """

    harmonic_limit: int
    quadrature_latitudes: tuple[float, ...]
    quadrature_longitudes: tuple[float, ...]
    conditioning_relative_error_budget: float
    threshold_mm_per_year: float = 12.0

    def __post_init__(self) -> None:
        """
        Requires a finite positive selection hyperparameter, fixed for this run.
        """

        if not np.isfinite(self.threshold_mm_per_year) or self.threshold_mm_per_year <= 0:

            raise ValueError("Selection threshold must be finite and positive.")


@dataclass(frozen=True)
class ReconstructionSettings:
    """
    Groups independently meaningful scientific and numerical policies for a trial.
    """

    history: HistoryPolicy
    time: TimePolicy
    spatial: SpatialPolicy
    normalization: NormalizationPolicy = NormalizationPolicy()
    initial_normalization: float = 1.0


@dataclass(frozen=True)
class RunInputs:
    """
    Freezes source identities, conversion references and upstream correction provenance.
    """

    sources: tuple[InputProvenance, ...]
    response: ModelSelection
    input_ewh_reference: EwhReference
    selected_ewh_reference: EwhReference
    pole_correction_provenance: str
    ocean_pole_correction_provenance: str


@dataclass(frozen=True)
class RunSpec:
    """
    Selects one rheology/load pair with frozen inputs and explicit scientific policies.
    """

    task_id: str
    mode: LoadMode
    inputs: RunInputs
    convention: HarmonicConvention
    settings: ReconstructionSettings
    schema_version: Literal[1] = 1


@dataclass(frozen=True)
class TimeAxis:
    """
    Maps Gregorian observations onto uniform seconds, including interpolation and extraction.
    """

    coordinates: xr.Dataset
    origin: str
    resampling: Literal["linear"] = "linear"
    seconds_per_year: float = 31557600.0


@dataclass(frozen=True)
class HistoryConstraints:
    """
    Preserves contemporary observations and per-harmonic continuity under historical scaling.
    """

    contemporary_trend: xr.DataArray
    observation_coefficients: xr.DataArray
    interpolation_flags: xr.DataArray
    join_offsets: xr.DataArray
    target_historical_trend_mm_per_year: float


@dataclass(frozen=True)
class LoadHistory:
    """
    Holds EWH harmonics, immutable constraints, and reconstruction diagnostics.
    """

    coefficients: xr.DataArray
    constraints: HistoryConstraints
    time_axis: TimeAxis
    convention: HarmonicConvention
    normalization: float
    provenance: tuple[InputProvenance, ...]


@dataclass(frozen=True)
class LoveNumberResponse:
    """
    Holds dimensionless complex responses at positive frequencies, excluding DC.
    """

    values: xr.DataArray
    elastic_values: xr.DataArray
    selection: ModelSelection
    coverage: xr.Dataset
    fourier_sign: Literal["exp(+i omega t)"] = "exp(+i omega t)"


@dataclass(frozen=True)
class StageDiagnostics:
    """
    Retains numerical diagnostics, fixed selections and labelled auxiliary products.
    """

    values: xr.Dataset
    masks: xr.Dataset
    auxiliary: xr.Dataset


@dataclass(frozen=True)
class StageResult:
    """
    Returns one stage's coefficients with explicit reference and diagnostic ownership.
    """

    stage: StageName
    coefficients: xr.DataArray
    diagnostics: StageDiagnostics
    convention: HarmonicConvention
    ewh_reference: EwhReference
    provenance: tuple[InputProvenance, ...]


@dataclass(frozen=True)
class NormalizationStep:
    """
    Records one fresh trial's denominator, processed trend, residual, and mask identity.
    """

    trial: int
    denominator: float
    processed_trend_mm_per_year: float
    residual_mm_per_year: float
    degree_one_mask_sha256: str
    leakage_mask_sha256: str


@dataclass(frozen=True)
class NormalizationReport:
    """
    Records all trials and their termination status without implying a successful product.
    """

    target_mm_per_year: float
    steps: tuple[NormalizationStep, ...]
    converged: bool
    reason: Literal["converged", "invalid_ratio", "stagnation", "trial_limit"]


@dataclass(frozen=True)
class RunResult:
    """
    Groups a complete trial's stage products and normalization evidence for explicit serialization.
    """

    spec: RunSpec
    time_axis: TimeAxis
    stages: tuple[StageResult, ...]
    normalization: NormalizationReport
    products: xr.Dataset


def validate_harmonics(coefficients: xr.DataArray, domain: Literal["time", "frequency"]) -> None:
    """
    Rejects malformed rectangular C/S payloads before synthesis, filtering, or inversion.
    """

    expected_dimensions = (domain, "cs", "degree", "order")

    if coefficients.dims != expected_dimensions:

        raise ValueError(f"Harmonics must have dimensions {expected_dimensions}.")

    for dimension in expected_dimensions:

        if dimension not in coefficients.coords or coefficients[dimension].dims != (dimension,):

            raise ValueError(f"Missing one-dimensional coordinate: {dimension}.")

    degree_count = coefficients.sizes["degree"]

    if (
        degree_count < 1
        or coefficients.sizes["order"] != degree_count
        or not np.array_equal(coefficients.degree.values, np.arange(degree_count))
        or not np.array_equal(coefficients.order.values, np.arange(degree_count))
        or not np.array_equal(coefficients.cs.values, ["C", "S"])
    ):

        raise ValueError("Harmonics require C/S and contiguous degree/order coordinates from zero.")

    expected_type = np.dtype("complex128" if domain == "frequency" else "float64")

    if coefficients.dtype != expected_type or not np.isfinite(coefficients.values).all():

        raise ValueError(f"Harmonic values must be finite {expected_type}.")

    invalid = np.arange(degree_count)[None, :] > np.arange(degree_count)[:, None]

    if np.any(coefficients.values[:, :, invalid] != 0) or np.any(
        coefficients.sel(cs="S", order=0).values != 0
    ):

        raise ValueError("Invalid triangular entries and sine order zero must be exactly zero.")

    if coefficients.attrs.get("units") != "mm":

        raise ValueError("Harmonic EWH payloads must declare units mm.")


@dataclass(frozen=True)
class BatchPolicy:
    """
    Records execution-only bounds, excluded from scientific resume identity.
    """

    harmonic_width: int = 256
    frequency_width: int = 512
    time_width: int = 64

    def __post_init__(self) -> None:
        """
        Rejects empty batches before workspaces are allocated.
        """

        if min(self.harmonic_width, self.frequency_width, self.time_width) < 1:

            raise ValueError("All batch widths must be positive.")


@dataclass(frozen=True)
class HistoryBatch:
    """
    Transfers owned float32 (N, stop-start) packed modes and their historical trends.
    """

    start: int
    stop: int
    values: np.ndarray
    historical_trend_mm_per_year: np.ndarray


@dataclass(frozen=True)
class ResponseBatch:
    """
    Borrows complex64 (positive Hz, degree, boundary, component) response blocks.
    """

    values: xr.DataArray
    elastic_values: xr.DataArray
    coverage: xr.Dataset
    selection: ModelSelection


@dataclass(frozen=True)
class SpectralBatch:
    """
    Borrows complex64 (frequency, mode) data with absolute half-open frequency/mode offsets.
    """

    frequency_start: int
    frequency_stop: int
    mode_start: int
    mode_stop: int
    values: np.ndarray


@dataclass(frozen=True)
class CompactRunSpec:
    """
    Versions compact publication independently of the unchanged v1 scientific configuration.
    """

    scientific: RunSpec
    schema_version: Literal[2] = 2
    packed_layout: Literal["cs-square-v1"] = "cs-square-v1"


@dataclass(frozen=True)
class CompactStage:
    """
    References one unique dated packed load field and shared mask/diagnostic names.
    """

    stage: StageName
    field: str
    mask_names: tuple[str, ...]
    diagnostic_names: tuple[str, ...]


@dataclass(frozen=True)
class CompactReference:
    """
    Pins harmonic and conversion conventions with immutable source identities.
    """

    convention: HarmonicConvention
    ewh_reference: EwhReference
    provenance: tuple[InputProvenance, ...]


@dataclass(frozen=True)
class CompactPayload:
    """
    Owns unique compact fields and references without retaining working spectra.
    """

    stages: tuple[CompactStage, ...]
    fields: xr.Dataset
    observations: xr.Dataset
    masks: xr.Dataset
    diagnostics: xr.Dataset
    constraints: xr.Dataset
    native_grid: xr.DataArray | None = None


@dataclass(frozen=True)
class CompactRunResult:
    """
    Retains dated physical fields and small diagnostics without extended scientific buffers.
    """

    spec: CompactRunSpec
    geometry: FourierGeometry
    sampling: SamplingPlan
    execution: BatchPolicy
    reference: CompactReference
    payload: CompactPayload
    normalization: NormalizationReport


@dataclass(frozen=True)
class OceanMeanTrendResult:
    """
    Retains nine buffered-ocean trend pairs and normalization evidence without physical fields.
    """

    spec: CompactRunSpec
    normalization: NormalizationReport
    trends: xr.Dataset
    ocean_mask_sha256: str
    ocean_area_m2: float


def validate_normalization(spec: RunSpec) -> None:
    """
    Keeps configurable stopping guards within the approved acceptance limits.
    """

    policy = spec.settings.normalization

    if (
        not 0 < policy.tolerance_mm_per_year <= 0.001
        or not 1 <= policy.max_trials <= 3
        or not 1 <= policy.stagnation_trials <= 5
        or not np.isfinite(spec.settings.initial_normalization)
        or spec.settings.initial_normalization <= 0
    ):

        raise ValueError(
            "Require positive normalization, tolerance <=0.001, and bounded trial guards."
        )
