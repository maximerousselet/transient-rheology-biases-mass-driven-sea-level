"""
Applies a serial, reference-aware DDK observation operator and one fixed-mask leakage iteration.
"""

import hashlib
import importlib
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr

from .compact import validate_response_batch
from .contracts import (
    BatchPolicy,
    EwhReference,
    HarmonicConvention,
    InputProvenance,
    ResponseBatch,
    StageDiagnostics,
    StageResult,
    TimeAxis,
    validate_harmonics,
)
from .harmonics import (
    analyse_grid,
    analyse_packed,
    check_convention,
    ewh_stokes_factor,
    synthesise_grid,
    synthesise_packed,
)
from .packing import batch_slices, pack_block, unpack_block
from .spectral import FourierGeometry, OwnedSpectrum

LEAKAGE_GRID_BYTES = 32 * 1024**2

__all__ = [
    "LEAKAGE_GRID_BYTES",
    "load_ddk_kernel",
    "apply_ddk",
    "ddk_scale",
    "leakage_samples",
    "to_time_domain",
    "correct_leakage",
    "correct_sample",
    "checked_ddk_matrix",
    "validate_packed_selection",
    "correct_packed_spectrum",
    "apply_packed_ddk",
    "correct_packed_leakage",
]


def checked_public_ddk_reader(provenance: InputProvenance, level: int) -> np.ndarray:
    """
    Certifies the pinned public-reader source and resource before consuming its blocks.
    """

    if level not in (2, 5, 7):

        raise ValueError("Kernel loading supports diagnostic DDK2 and reconstruction DDK5/DDK7.")

    module = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")
    configured = Path(module.apply_ddk_filter_dir) / f"DDK{level}.ddk"

    if configured.resolve() != provenance.path.resolve():

        raise ValueError("DDK provenance does not identify the configured public-reader path.")

    content = configured.read_bytes()
    digest = hashlib.sha256(content).hexdigest()

    if module.__file__ is None:

        raise ValueError("Toolbox reader has no source location.")

    expected = [
        line.split("\t")
        for line in (Path(module.__file__).parents[2] / "resources.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.split("\t")[2:3] == [f"resources/kernels/DDK/DDK{level}.ddk"]
    ]

    if (
        len(expected) != 1
        or digest != expected[0][0]
        or len(content) != int(expected[0][1])
        or digest != provenance.sha256
        or len(content) != provenance.size_bytes
    ):

        raise ValueError("DDK bytes disagree with provenance or the pinned toolbox manifest.")

    return module.read_ddk_filter(level)


def load_ddk_kernel(
    provenance: InputProvenance, level: int, harmonic_limit: int | None = None
) -> xr.Dataset:
    """
    Loads verified pinned DDK bytes through the toolbox public reader, without pooled filtering.
    """

    blocks = checked_public_ddk_reader(provenance, level)
    available = blocks.shape[1] - 1
    limit = available if harmonic_limit is None else harmonic_limit

    if isinstance(limit, bool) or not isinstance(limit, int) or not 2 <= limit <= available:

        raise ValueError("Requested DDK degrees exceed the public kernel coverage.")

    matrix = np.zeros((2, limit + 1, limit + 1, limit + 1))

    for cs in range(2):

        for order in range(limit + 1):

            start = max(2, order)
            count = limit + 1 - start

            if count > 0 and (cs == 0 or order > 0):

                block = np.asarray(blocks[cs, order], dtype=float)

                if block.ndim != 2 or min(block.shape) < count or not np.isfinite(block).all():

                    raise ValueError("Malformed DDK matrix block.")

                matrix[cs, order, start:, start:] = block.T[:count, :count]

    return xr.Dataset(
        {"matrix": (("cs", "order", "output_degree", "input_degree"), matrix)},
        coords={
            "cs": ["C", "S"],
            "order": np.arange(limit + 1),
            "output_degree": np.arange(limit + 1),
            "input_degree": np.arange(limit + 1),
        },
        attrs={
            "level": level,
            "sha256": provenance.sha256,
            "domain": "dimensionless Stokes",
            "source": str(provenance.path),
            "low_degrees": "0 and 1 unchanged",
            "orientation": "output_degree,input_degree; upstream block transposed",
        },
    )


def apply_ddk(
    coefficients: xr.DataArray,
    kernel: xr.Dataset,
    reference: EwhReference,
    load_potential: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Converts EWH to Stokes, mixes degrees serially, then converts back with the same reference.
    """

    validate_harmonics(coefficients, "frequency" if "frequency" in coefficients.dims else "time")
    limit = coefficients.sizes["degree"] - 1

    matrix = checked_ddk_matrix(kernel, limit)

    if load_potential is not None and (
        "frequency" not in coefficients.dims
        or not np.array_equal(coefficients.frequency.values, load_potential.frequency.values)
    ):

        raise ValueError("Selected DDK conversion requires matching spectral frequencies.")

    scale = ddk_scale(reference, limit, len(coefficients), load_potential)
    stokes = coefficients.copy(data=coefficients.values / scale)
    result = stokes.copy(deep=True)

    for cs in range(2):

        for order in range(limit + 1):

            start = max(2, order)

            if start <= limit:

                block = matrix.values[cs, order, start : limit + 1, start : limit + 1]
                result.values[:, cs, start:, order] = stokes.values[:, cs, start:, order] @ block.T

    result.values *= scale
    result.values[:, :, :2, :] = coefficients.values[:, :, :2, :]
    result.attrs = coefficients.attrs.copy()
    result.attrs["ddk_level"] = kernel.attrs.get("level", "synthetic")

    return result


def ddk_scale(
    reference: EwhReference,
    limit: int,
    count: int,
    load_potential: xr.DataArray | None = None,
) -> np.ndarray:
    """
    Returns broadcastable mm-per-Stokes factors, using selected load k at each supplied frequency.
    """

    degrees = xr.DataArray(np.arange(limit + 1), dims="degree")
    elastic = ewh_stokes_factor(reference, degrees).values

    if load_potential is None:

        return elastic[None, None, :, None]

    if (
        load_potential.dims != ("frequency", "degree")
        or load_potential.sizes["frequency"] != count
        or not np.array_equal(load_potential.degree.values, np.arange(1, limit + 1))
        or not np.isfinite(load_potential.values).all()
    ):

        raise ValueError("DDK load response requires finite frequency-by-degree values.")

    denominator = 1 + load_potential.sel(degree=slice(2, None)).values

    if np.any(np.abs(denominator) <= np.spacing(np.real(denominator).dtype.type(1))):

        raise ValueError("DDK load response has singular conversion denominators.")

    scale = np.broadcast_to(elastic, (count, limit + 1)).astype(np.complex128).copy()
    direct = (
        reference.earth_radius_m
        * reference.earth_density_kg_m3
        * 1000
        / (3 * reference.water_density_kg_m3)
    )
    scale[:, 2:] = direct * (2 * np.arange(2, limit + 1) + 1) / denominator
    return scale[:, None, :, None]


def to_time_domain(stage: StageResult, time_axis: TimeAxis) -> StageResult:
    """
    Inverts an explicitly labelled full FFT after conjugacy, frequency and roundoff checks.
    """

    coefficients = stage.coefficients
    validate_harmonics(coefficients, "frequency")
    coordinates = time_axis.coordinates
    count = coefficients.sizes["frequency"]

    if "time" not in coordinates.coords or "frequency" not in coordinates.coords:

        raise ValueError("Inverse FFT requires explicit time and frequency coordinates.")

    if coordinates.time.dims != ("time",) or coordinates.frequency.dims != ("frequency",):

        raise ValueError("Inverse FFT coordinates must be one-dimensional.")

    time = coordinates.time.values

    if count < 3 or count % 2 != 1 or time.size != count or not np.isfinite(time).all():

        raise ValueError("Inverse FFT requires matching odd-length finite time coordinates.")

    steps = np.diff(time)

    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-12, atol=0):

        raise ValueError("Inverse FFT requires uniform increasing physical seconds.")

    expected = np.fft.fftfreq(count, float(steps[0]))

    if not np.array_equal(
        coefficients.frequency.values, coordinates.frequency.values
    ) or not np.allclose(coefficients.frequency.values, expected, rtol=1e-12, atol=0):

        raise ValueError("Frequency coordinates disagree with the declared physical time grid.")

    values = coefficients.values
    tolerance = 64 * sys.float_info.epsilon * max(1.0, float(np.max(np.abs(values))))

    if np.max(np.abs(values - values[(-np.arange(count)) % count].conj())) > tolerance:

        raise ValueError("Spectrum violates conjugate symmetry.")

    inverse = np.fft.ifft(values, axis=0)
    imaginary = float(np.max(np.abs(np.imag(inverse))))

    if imaginary > tolerance:

        raise ValueError("Inverse FFT has excessive imaginary residuals.")

    result = xr.DataArray(
        np.real(inverse),
        dims=("time", "cs", "degree", "order"),
        coords={
            "time": coordinates.time,
            "cs": coefficients.cs,
            "degree": coefficients.degree,
            "order": coefficients.order,
        },
        attrs=coefficients.attrs.copy(),
    )
    diagnostics = stage.diagnostics.values.copy(deep=True)
    diagnostics["inverse_fft_imaginary_max_mm"] = xr.DataArray(imaginary)

    return replace(
        stage,
        coefficients=result,
        diagnostics=replace(stage.diagnostics, values=diagnostics),
    )


def correct_sample(
    stage: StageResult,
    selection: xr.Dataset,
    kernel: xr.Dataset,
    load_potential: xr.DataArray | None = None,
) -> tuple[xr.DataArray, tuple[complex, complex]]:
    """
    Constructs and filters one forward model, returning signed correction and mean diagnostics.
    """

    grid = synthesise_grid(stage.coefficients, selection.lat, selection.lon, stage.convention)
    uniform = (grid * selection.cell_area_m2).where(selection.leakage_selection, 0).sum(
        ("lat", "lon")
    ) / selection.cell_area_m2.where(selection.leakage_selection, 0).sum()
    forward = xr.where(selection.leakage_selection, uniform, grid).transpose(
        stage.coefficients.dims[0], "lat", "lon"
    )
    forward.attrs = {"units": "mm"}
    baseline = xr.where(selection.leakage_selection, uniform, xr.where(selection.ocean, 0, grid))
    projected = analyse_grid(
        forward,
        selection.cell_area_m2,
        stage.coefficients.sizes["degree"] - 1,
        stage.convention,
    )
    filtered = apply_ddk(projected, kernel, stage.ewh_reference, load_potential)
    difference = (
        synthesise_grid(filtered, selection.lat, selection.lon, stage.convention) - baseline
    )
    updated = grid + xr.where(selection.ocean, -difference, difference)
    updated.attrs = {"units": "mm"}
    result = analyse_grid(
        updated,
        selection.cell_area_m2,
        stage.coefficients.sizes["degree"] - 1,
        stage.convention,
    )

    before = (grid * selection.cell_area_m2).sum() / selection.cell_area_m2.sum()
    after = (updated * selection.cell_area_m2).sum() / selection.cell_area_m2.sum()
    return result, (
        (complex(before), complex(after))
        if "frequency" in stage.coefficients.dims
        else (float(before), float(after))
    )


def correct_leakage(
    stage: StageResult,
    selection: xr.Dataset,
    kernel: xr.Dataset,
    load_potential: xr.DataArray | None = None,
) -> StageResult:
    """
    Corrects time or spectral loads with fixed masks, retaining spectral DC.
    """

    domain = "frequency" if "frequency" in stage.coefficients.dims else "time"
    validate_harmonics(stage.coefficients, domain)

    if (domain == "frequency") != (load_potential is not None):

        raise ValueError(
            "Spectral leakage requires a selected load response; time leakage is elastic."
        )

    if load_potential is not None:

        if not np.array_equal(stage.coefficients.frequency, load_potential.frequency):

            raise ValueError("Leakage load response must match the complete spectral axis.")

        ddk_scale(
            stage.ewh_reference,
            stage.coefficients.sizes["degree"] - 1,
            len(stage.coefficients),
            load_potential,
        )

    if stage.ewh_reference.reference_frame != stage.convention.reference_frame:

        raise ValueError("Stage harmonic frame disagrees with its EWH conversion reference.")

    if not {"ocean", "leakage_selection", "cell_area_m2"}.issubset(selection.data_vars):

        raise ValueError("Leakage requires explicit ocean, selection and cell area variables.")

    ocean = selection.ocean
    selected = selection.leakage_selection
    area = selection.cell_area_m2
    xr.align(ocean, selected, area, stage.diagnostics.masks, join="exact")

    if (
        ocean.dims != ("lat", "lon")
        or selected.dims != ocean.dims
        or ocean.dtype != bool
        or selected.dtype != bool
        or bool((selected & ~ocean).any())
    ):

        raise ValueError("Leakage selection must be a Boolean subset of the geographic ocean.")

    if (
        area.dims != ocean.dims
        or area.attrs.get("units") != "m2"
        or not np.isfinite(area.values).all()
        or np.any(area.values <= 0)
        or float(area.where(selected, 0).sum()) <= 0
    ):

        raise ValueError("Leakage requires positive finite areas and a nonempty selected ocean.")

    corrected, diagnostics = leakage_samples(stage, selection, kernel, load_potential)

    values = stage.diagnostics.values.copy(deep=True)
    values["leakage_global_mean_before_mm"] = xr.DataArray(
        diagnostics[:, 0], dims=domain, coords={domain: corrected[domain]}
    )
    values["leakage_global_mean_after_mm"] = xr.DataArray(
        diagnostics[:, 1], dims=domain, coords={domain: corrected[domain]}
    )
    values["leakage_projection_rms_mm"] = xr.DataArray(
        diagnostics[:, 2], dims=domain, coords={domain: corrected[domain]}
    )
    values["leakage_c00_change_mm"] = corrected.sel(
        cs="C", degree=0, order=0
    ) - stage.coefficients.sel(cs="C", degree=0, order=0)
    values.attrs.update(
        {
            "leakage_iterations": 1,
            "ddk_conversion": (
                "selected frequency-dependent"
                if load_potential is not None
                else "elastic reference"
            ),
            "ddk_dc_policy": "spectral DC unchanged",
            "ddk_level": kernel.attrs.get("level", "synthetic"),
            "ddk_sha256": kernel.attrs.get("sha256", "synthetic"),
            "observation_operator_limit": (
                "DDK7 approximates M-SSA; no lobe-edge or data-dependent response"
            ),
            "mass_note": (
                "No global conservation imposed; projection and signed update are diagnosed"
            ),
        }
    )
    masks = stage.diagnostics.masks.copy(deep=True)

    for name in ("ocean", "leakage_selection", "cell_area_m2"):

        masks[name] = selection[name].copy(deep=True)

    masks["leakage_selection"].attrs.update(
        {
            "sha256": hashlib.sha256(selected.values.tobytes()).hexdigest(),
            "selected_area_m2": float(area.where(selected, 0).sum()),
        }
    )

    return replace(
        stage,
        stage="leakage",
        coefficients=corrected,
        diagnostics=StageDiagnostics(values, masks, stage.diagnostics.auxiliary.copy(deep=True)),
    )


def leakage_samples(
    stage: StageResult,
    selection: xr.Dataset,
    kernel: xr.Dataset,
    load_potential: xr.DataArray | None,
) -> tuple[xr.DataArray, np.ndarray]:
    """
    Processes bounded spatial samples, using spectral load responses and retaining DC unchanged.
    """

    domain = stage.coefficients.dims[0]
    corrected = stage.coefficients.copy(deep=True)
    diagnostics = np.zeros((len(stage.coefficients), 3), dtype=stage.coefficients.dtype)

    # One sample at a time bounds quadrature storage independently of history length.
    for index in range(len(stage.coefficients)):

        if domain == "frequency" and stage.coefficients.frequency.values[index] == 0:

            continue

        section = {domain: slice(index, index + 1)}
        trial = replace(stage, coefficients=stage.coefficients.isel(section))
        potential = None if load_potential is None else load_potential.isel(section)
        result, means = correct_sample(trial, selection, kernel, potential)
        corrected.values[index] = result.values[0]
        diagnostics[index] = (
            [*means, result.attrs["projection_rms_mm"]]
            if domain == "frequency"
            else [means[0].real, means[1].real, result.attrs["projection_rms_mm"]]
        )

    return corrected, diagnostics


def correct_packed_leakage(
    values: np.ndarray,
    selection: xr.Dataset,
    kernel: xr.Dataset,
    reference: EwhReference,
    convention: HarmonicConvention,
    batches: BatchPolicy,
    error_budget: float,
    load_potential: xr.DataArray | None = None,
) -> np.ndarray:
    """
    Returns a packed block after one fixed-mask linear correction, including spectral DC.
    """

    limit = int(np.sqrt(values.shape[1])) - 1
    unpack_block(values[:1], limit, 1)
    check_convention(convention)

    if reference.reference_frame != convention.reference_frame:

        raise ValueError("Packed leakage reference and harmonic frame must agree.")

    validate_packed_selection(selection)
    weights = np.where(selection.leakage_selection.values, selection.cell_area_m2.values, 0)
    weights = (weights / weights.sum()).astype(np.float32)
    grid = synthesise_packed(
        values, selection.lat, selection.lon, convention, batches.frequency_width
    )
    uniform = np.sum(grid * weights, axis=(1, 2))[:, None, None]
    difference = grid.copy()
    np.copyto(difference, uniform, where=selection.leakage_selection.values)
    projected = analyse_packed(
        difference,
        selection.cell_area_m2,
        limit,
        convention,
        batches.frequency_width,
        error_budget,
    )[0]
    del difference
    filtered = apply_packed_ddk(
        projected, kernel, reference, batches.frequency_width, load_potential
    )
    del projected
    difference = synthesise_packed(
        filtered, selection.lat, selection.lon, convention, batches.frequency_width
    )
    del filtered
    np.subtract(difference, uniform, out=difference, where=selection.leakage_selection.values)
    np.subtract(difference, grid, out=difference, where=~selection.ocean.values)
    np.negative(difference, out=difference, where=selection.ocean.values)
    grid += difference
    del difference
    return analyse_packed(
        grid,
        selection.cell_area_m2,
        limit,
        convention,
        batches.frequency_width,
        error_budget,
    )[0]


def validate_packed_selection(selection: xr.Dataset) -> None:
    """
    Checks one fixed leakage mask against its geographic ocean and native quadrature.
    """

    ocean, selected, area = (
        selection.ocean,
        selection.leakage_selection,
        selection.cell_area_m2,
    )
    xr.align(ocean, selected, area, join="exact")

    if any(
        (
            ocean.dims != ("lat", "lon"),
            selected.dims != ocean.dims,
            area.dims != ocean.dims,
            ocean.dtype != bool,
            selected.dtype != bool,
            bool((selected & ~ocean).any()),
            not np.isfinite(area.values).all(),
            np.any(area.values <= 0),
            area.attrs.get("units") != "m2",
            not bool(selected.any()),
        )
    ):

        raise ValueError(
            "Packed leakage requires fixed Boolean selections and positive native areas."
        )


def apply_packed_ddk(
    values: np.ndarray,
    kernel: xr.Dataset,
    reference: EwhReference,
    max_samples: int,
    load_potential: xr.DataArray | None = None,
) -> np.ndarray:
    """
    Applies the serial Stokes-domain DDK operator to a bounded single-precision packed block.
    """

    limit = int(np.sqrt(values.shape[1])) - 1
    rectangular = unpack_block(values, limit, max_samples)
    matrix = checked_ddk_matrix(kernel, limit)
    scale = ddk_scale(reference, limit, len(values), load_potential).astype(
        np.complex64 if load_potential is not None else np.float32
    )
    stokes = rectangular / scale
    filtered = stokes.copy()

    for cs in range(2):

        for order in range(limit + 1):

            start = max(2, order)

            if start <= limit:

                block = matrix.values[cs, order, start : limit + 1, start : limit + 1].astype(
                    np.float32
                )
                filtered[:, cs, start:, order] = stokes[:, cs, start:, order] @ block.T

    filtered *= scale
    filtered[:, :, :2, :] = rectangular[:, :, :2, :]
    return pack_block(filtered, max_samples)


def checked_ddk_matrix(kernel: xr.Dataset, limit: int) -> xr.DataArray:
    """
    Validates labelled serial kernel blocks shared by both precision boundaries.
    """

    if "matrix" not in kernel:

        raise ValueError("DDK kernel is missing its matrix variable.")

    matrix = kernel.matrix

    if (
        matrix.dims != ("cs", "order", "output_degree", "input_degree")
        or kernel.attrs.get("domain") != "dimensionless Stokes"
    ):

        raise ValueError("DDK kernel must declare labelled Stokes-domain matrix blocks.")

    for coordinate in ("order", "input_degree", "output_degree"):

        if (
            not np.array_equal(matrix[coordinate].values, np.arange(matrix.sizes[coordinate]))
            or matrix.sizes[coordinate] <= limit
        ):

            raise ValueError("DDK kernel does not cover the requested contiguous degrees.")

    if not np.array_equal(matrix.cs.values, ["C", "S"]) or not np.isfinite(matrix.values).all():

        raise ValueError("DDK kernel must contain finite C/S blocks.")

    return matrix


def correct_packed_spectrum(
    workspace: OwnedSpectrum,
    selection: xr.Dataset,
    kernel: xr.Dataset,
    reference: EwhReference,
    convention: HarmonicConvention,
    batches: BatchPolicy,
    error_budget: float,
    response_at: Callable[[np.ndarray], ResponseBatch] | None = None,
    geometry: FourierGeometry | None = None,
) -> OwnedSpectrum:
    """
    Transfers and updates one packed spectrum in bounded blocks with no complete stage copy.
    """

    if (response_at is None) != (geometry is None):

        raise ValueError(
            "Selected spectral leakage requires both geometry and a response provider."
        )

    values = workspace.take()

    if geometry is not None and len(values) != len(geometry.frequencies):

        raise ValueError("Leakage spectrum must cover the complete Fourier geometry.")

    spatial_width = batches.frequency_width

    if spatial_width * selection.ocean.size * values.dtype.itemsize > LEAKAGE_GRID_BYTES:

        spatial_width = min(spatial_width, batches.time_width)

    for block in batch_slices(len(values), spatial_width):

        potential = None

        if response_at is not None and geometry is not None:

            block = slice(max(1, block.start), block.stop)

            if block.start == block.stop:

                continue

            frequencies = geometry.frequencies[block]
            response = response_at(frequencies)
            validate_response_batch(response, frequencies)

            if response.selection.reference_frame != convention.reference_frame:

                raise ValueError("Leakage response must use the selected harmonic frame.")

            potential = response.values.sel(boundary="load", component="k", drop=True)

        values[block] = correct_packed_leakage(
            values[block],
            selection,
            kernel,
            reference,
            convention,
            batches,
            error_budget,
            potential,
        )

    return OwnedSpectrum(values)
