"""
Measures saved scientific differences without treating roundoff as a fingerprint failure.
"""

from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from .contracts import CompactRunResult, InputProvenance, SpatialPolicy
from .figure_products import buffered_ocean
from .ocean import coastal_ocean
from .ocean_trends import ocean_mean_operator
from .study_preparation import geographic_masks
from .trends import compute_time_trend

__all__ = [
    "array_difference",
    "labelled_difference",
    "compare_members",
    "compare_values",
    "ocean_trends",
    "grace_ocean_trends",
    "geographic_source",
]


def array_difference(
    first: np.ndarray, second: np.ndarray, name: str, atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Measures finite pairs in float64/complex128 and checks all nonfinite values separately.
    """

    if first.shape != second.shape:

        return [f"{name}: shapes differ"], []

    if first.dtype.kind not in "fc" or second.dtype.kind not in "fc":

        return ([] if np.array_equal(first, second) else [f"{name}: values differ"]), []
    dtype = np.complex128 if np.iscomplexobj(first) or np.iscomplexobj(second) else np.float64
    left, right = first.astype(dtype), second.astype(dtype)
    valid = np.isfinite(left) & np.isfinite(right)
    delta = right[valid] - left[valid]
    reports = [f"{name}: finite_pairs={delta.size}/{left.size}"]

    if delta.size:

        reports.append(
            f"{name}: bias={delta.mean():.9g}, "
            f"rms={np.sqrt(np.mean(np.abs(delta) ** 2)):.9g}, "
            f"max_abs={np.max(np.abs(delta)):.9g}"
        )
    failures = (
        []
        if np.allclose(right, left, atol=atol, rtol=rtol, equal_nan=True)
        else [f"{name}: exceeds tolerance or nonfinite pattern differs"]
    )
    return failures, reports


def labelled_difference(
    first: xr.Dataset | xr.DataArray,
    second: xr.Dataset | xr.DataArray,
    name: str,
    atol: float,
    rtol: float,
) -> tuple[list[str], list[str]]:
    """
    Keeps coordinates, dimensions and physical units strict while measuring variable values.
    """

    if isinstance(first, xr.DataArray) and isinstance(second, xr.DataArray):

        if (
            first.dims != second.dims
            or not first.coords.equals(second.coords)
            or first.attrs.get("units") != second.attrs.get("units")
        ):

            return [f"{name}: coordinates, dimensions or units differ"], []
        failures, reports = array_difference(first.values, second.values, name, atol, rtol)
        return failures, [f"{name}: units={first.attrs.get('units', 'unspecified')}", *reports]

    if isinstance(first, xr.Dataset) and isinstance(second, xr.Dataset):

        if set(first.data_vars) != set(second.data_vars) or not first.coords.equals(second.coords):

            return [f"{name}: coordinates or variable inventory differs"], []
        return compare_members(
            {str(key): first[key] for key in first.data_vars},
            {str(key): second[key] for key in second.data_vars},
            name,
            atol,
            rtol,
        )
    return [f"{name}: labelled types differ"], []


def compare_members(
    first: dict[str, object], second: dict[str, object], name: str, atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Combines measurements of structured scientific objects.
    """

    if first.keys() != second.keys():

        return [f"{name}: member inventory differs"], []
    failures, reports = [], []

    for key, value in first.items():

        changed, measured = compare_values(value, second[key], f"{name}.{key}", atol, rtol)
        failures.extend(changed)
        reports.extend(measured)
    return failures, reports


def compare_values(
    first: object, second: object, name: str, atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Returns failures and numeric measurements; signed differences are second minus first.
    """

    if isinstance(first, (xr.Dataset, xr.DataArray)) and isinstance(
        second, (xr.Dataset, xr.DataArray)
    ):

        return labelled_difference(first, second, name, atol, rtol)

    if isinstance(first, np.ndarray) and isinstance(second, np.ndarray):

        return array_difference(first, second, name, atol, rtol)

    if is_dataclass(first) and is_dataclass(second) and type(first) is type(second):

        return compare_members(
            {field.name: getattr(first, field.name) for field in fields(first)},
            {field.name: getattr(second, field.name) for field in fields(second)},
            name,
            atol,
            rtol,
        )

    if isinstance(first, (tuple, list)) and isinstance(second, type(first)):

        return compare_members(
            {str(index): value for index, value in enumerate(first)},
            {str(index): value for index, value in enumerate(second)},
            name,
            atol,
            rtol,
        )

    if isinstance(first, float) and isinstance(second, float):

        return array_difference(np.asarray(first), np.asarray(second), name, atol, rtol)
    return ([] if first == second else [f"{name}: values differ"]), []


def ocean_trends(result: CompactRunResult) -> xr.Dataset:
    """
    Fits saved 2003–2022 fields and integrates over the geographic 300 km buffered ocean.
    """

    payload = result.payload
    ocean = payload.masks.get("ocean_buffered")

    if ocean is None:

        ocean = buffered_ocean(result, payload.masks.ocean, 300)
    weights = np.where(ocean.values, payload.masks.area.values, 0.0)
    total = float(weights.sum())

    if not np.isfinite(total) or total <= 0:

        raise ValueError("Numerical comparison requires a nonempty buffered ocean.")
    operator = ocean_mean_operator(payload, result.spec.scientific, weights / total)
    trends = {}

    for name, field in payload.fields.data_vars.items():

        if field.dims != ("date", "packed_row", "packed_col"):

            continue
        selected = field.sel(date=slice("2003-01-01", "2022-12-31"))
        slope = compute_time_trend(selected.astype(np.float64), "date").trend
        trends[str(name)] = xr.DataArray(
            float(slope.values.reshape(-1) @ operator), attrs={"units": "mm yr-1"}
        )
    return xr.Dataset(trends)


def grace_ocean_trends(dataset: xr.Dataset) -> xr.Dataset:
    """
    Uses pinned land polygons and spherical cell areas on the unmodified GRACE grid.
    """

    source = geographic_source()
    policy = SpatialPolicy(0, tuple(dataset.lat.values), tuple(dataset.lon.values), 1.0)
    masks = geographic_masks(source, policy, 6371000.0)
    ocean = coastal_ocean(masks.ocean.astype(bool), 6371000.0, 300, source)
    weights = masks.cell_area_m2.where(ocean, 0)
    total = float(weights.sum())

    if not np.isfinite(total) or total <= 0:

        raise ValueError("GRACE comparison requires a nonempty buffered ocean.")
    weights /= total
    field = dataset.ewh.sel(time=slice("2003-01-01", "2022-12-31"))
    means = []

    for start in range(0, field.sizes["time"], 8):

        block = field.isel(time=slice(start, start + 8)).transpose("time", "lat", "lon")
        values = np.asarray(block.values, dtype=np.float64)

        if not np.isfinite(values[:, ocean.values]).all():

            raise ValueError("Ocean EWH contains missing or infinite values.")
        means.extend(np.sum(np.where(ocean.values, values, 0) * weights.values, axis=(1, 2)))
    series = xr.DataArray(means, dims="time", coords={"time": field.time}, attrs=field.attrs)
    return xr.Dataset({"ewh_ocean_trend": compute_time_trend(series).trend})


def geographic_source() -> InputProvenance:
    """
    Resolves the library-owned pinned geographic input without external producer paths.
    """

    root = Path(__file__).parent / "data"
    path = root / "geopandas-continents.zip"
    return InputProvenance(
        path,
        "1926c621afd6ac67c3f36639bb1236134a48d82226dc675d3e3df53d02d2a3de",
        path.stat().st_size,
        "spatial_geometry",
        "Bundled geographic land polygons",
        (),
    )
