"""
Reduces native harmonic trends to buffered-ocean scalars before worker publication.
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from .contracts import (
    CompactPayload,
    CompactRunSpec,
    NormalizationReport,
    OceanMeanTrendResult,
    RunSpec,
)
from .histories import PreparedHistory, history_statistics
from .packing import mode_indices
from .pole_tide import reconstruction_reference_factor
from .regular_harmonics import associated_polynomials
from .spectral import historical_trend, sample_block
from .trends import decimal_years

__all__ = [
    "HistoricalTrendCollector",
    "PRODUCTS",
    "summarize_ocean_trends",
    "trend_coefficients",
    "mean_ocean_trend",
    "ocean_mean_operator",
    "validate_ocean_trends",
]

PRODUCTS = {
    "correctionless_load": "history",
    "after_pole_tide_load": "pole_tide",
    "after_reestimation_load": "reestimation",
    "after_degree_one_load": "degree_one",
    "after_leakage_correction_load": "leakage",
    "geoid_anomaly": "geoid",
    "ocean_bottom_deformation": "obd",
}


@dataclass
class HistoricalTrendCollector:
    """
    Reduces bounded inverse buffers to one small harmonic slope vector per product.
    """

    prepared: PreparedHistory
    trends: dict[str, np.ndarray]
    years: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """
        Prepares the small contemporary OLS coordinate once for every bounded field reduction.
        """

        self.years = decimal_years(xr.DataArray(self.prepared.sampling.dates, dims="date")).values

    def retain(self, name: str, slopes: np.ndarray, saved: np.ndarray) -> None:
        """
        Reduces dated load samples immediately to one slope vector per reporting period.
        """

        self.trends[name] = np.stack((slopes, historical_trend(saved, self.years)))

    def __call__(self, name: str, block: slice, temporal: np.ndarray) -> None:
        """
        Extracts the complete 1900-2002 slope before the caller releases its temporal block.
        """

        name = "degree_one" if name == "load" else name

        if name not in self.trends:

            self.trends[name] = np.empty(
                (2, (self.prepared.spec.settings.spatial.harmonic_limit + 1) ** 2),
                dtype=np.float64,
            )
        self.trends[name][0, block] = history_statistics(self.prepared, temporal)
        self.trends[name][1, block] = historical_trend(
            sample_block(temporal, self.prepared.sampling, self.prepared.geometry),
            self.years,
        )


def trend_coefficients(
    spec: RunSpec, historical: dict[str, np.ndarray], period: str
) -> dict[str, np.ndarray]:
    """
    Forms dated-stage slopes and the explicitly defined degree-one and pole components.
    """

    modes = mode_indices(spec.settings.spatial.harmonic_limit)
    coefficients = {
        name: historical[name][0 if period == "historical" else 1] for name in PRODUCTS.values()
    }
    selected = {name: coefficients[field] for name, field in PRODUCTS.items()}
    selected["degree_one"] = np.where(modes[:, 1] == 1, coefficients["degree_one"], 0)
    factors = reconstruction_reference_factor(
        spec,
        xr.DataArray(np.arange(spec.settings.spatial.harmonic_limit + 1), dims="degree"),
    ).values[modes[:, 1]]
    selected["pole_tide"] = np.where(
        (modes[:, 1] == 2) & (modes[:, 2] == 1),
        coefficients["pole_tide"] - factors * coefficients["history"],
        0,
    )
    return selected


def ocean_mean_operator(payload: CompactPayload, spec: RunSpec, weights: np.ndarray) -> np.ndarray:
    """
    Integrates separable harmonic basis factors without allocating a point-by-mode basis or maps.
    """

    limit = spec.settings.spatial.harmonic_limit
    polynomials = associated_polynomials(np.deg2rad(payload.masks.lat.values), limit)
    longitude = np.deg2rad(payload.masks.lon.values)
    angular = np.stack(
        [
            weights @ function(order * longitude).astype(np.float32)
            for function in (np.cos, np.sin)
            for order in range(limit + 1)
        ]
    ).reshape(2, limit + 1, len(payload.masks.lat))
    operator = np.asarray(
        [
            polynomials[degree, order].astype(np.float32) @ angular[cosine, order]
            for cosine, degree, order in mode_indices(limit)
        ]
    )

    if spec.convention.mass_convention == "zero":

        operator[0] = 0
    return operator


def mean_ocean_trend(values: np.ndarray, operator: np.ndarray) -> float:
    """
    Applies one buffered-ocean linear functional with float64 scalar accumulation.
    """

    return float(np.asarray(values, dtype=np.float32).astype(np.float64) @ operator)


def summarize_ocean_trends(
    spec: RunSpec,
    report: NormalizationReport,
    payload: CompactPayload,
    historical: dict[str, np.ndarray],
) -> OceanMeanTrendResult:
    """
    Fits both periods before reducing nine products over one area-weighted buffered ocean.
    """

    mask = payload.masks.ocean_buffered.values
    area = np.where(mask, payload.masks.area.values, 0.0)
    total = float(area.sum())

    if not np.isfinite(total) or total <= 0:

        raise ValueError("Ocean trend exports require a nonempty buffered ocean.")
    operator = ocean_mean_operator(payload, spec, area / total)
    results = {name: [] for name in (*PRODUCTS, "degree_one", "pole_tide")}

    for period in ("historical", "contemporary"):

        for name, values in trend_coefficients(spec, historical, period).items():

            results[name].append(mean_ocean_trend(values, operator))

    trends = xr.Dataset(
        {
            name: ("period", np.asarray(values), {"units": "mm yr-1"})
            for name, values in results.items()
        },
        coords={"period": ["historical", "contemporary"]},
        attrs={
            "historical_interval": "[1900-01-01,2003-01-01)",
            "contemporary_interval": "[2003-01-01,2023-01-01)",
            "coastal_buffer_km": 300,
            "mean_domain": "geographic buffered ocean; area weighted; no trend threshold",
            "degree_one": "degree-one component after inversion",
            "pole_tide": "reference-aligned replacement increment restricted to degree/order 2,1",
            "retained_trial": report.steps[-1].trial,
        },
    )
    result = OceanMeanTrendResult(
        CompactRunSpec(spec),
        report,
        trends,
        hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
        total,
    )
    validate_ocean_trends(result)
    return result


def validate_ocean_trends(result: OceanMeanTrendResult) -> None:
    """
    Rejects incomplete scalar inventories, changed periods and inconsistent trial reports.
    """

    trends = result.trends
    report = result.normalization

    if (
        result.spec.scientific.mode != "trend"
        or set(trends.data_vars) != {*PRODUCTS, "degree_one", "pole_tide"}
        or not np.array_equal(trends.period.values, ["historical", "contemporary"])
        or trends.attrs.get("historical_interval") != "[1900-01-01,2003-01-01)"
        or trends.attrs.get("contemporary_interval") != "[2003-01-01,2023-01-01)"
    ):

        raise ValueError("Incorrect ocean trend product inventory or periods.")

    if (
        trends.attrs.get("coastal_buffer_km") != 300
        or not np.isfinite(result.ocean_area_m2)
        or result.ocean_area_m2 <= 0
        or len(result.ocean_mask_sha256) != 64
    ):

        raise ValueError("Invalid buffered-ocean area or mask identity.")

    if not report.steps or trends.attrs.get("retained_trial") != report.steps[-1].trial:

        raise ValueError("Incomplete buffered ocean trend summary or trial association.")

    for values in trends.data_vars.values():

        if (
            values.dims != ("period",)
            or values.shape != (2,)
            or not np.isfinite(values.values).all()
            or values.attrs.get("units") != "mm yr-1"
        ):

            raise ValueError("Ocean trend products require two finite scalars in mm/year.")
