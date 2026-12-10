"""
Applies the selected load-potential ratio exactly once after pole replacement.
"""

from dataclasses import replace

import numpy as np
import xarray as xr

from .contracts import (
    FourierGeometry,
    LoveNumberResponse,
    ResponseBatch,
    RunSpec,
    SpectralBatch,
    StageResult,
    validate_harmonics,
)
from .harmonics import ewh_stokes_factor
from .love_numbers import reestimation_ratio
from .packing import mode_indices
from .pole_tide import spectral_response, validate_batch_response

__all__ = ["reestimate_load", "reestimate_batch"]


def reestimate_load(stage: StageResult, response: LoveNumberResponse, spec: RunSpec) -> StageResult:
    """
    Converts selected-elastic EWH to selected-response EWH, retaining spatial degrees zero and one.
    """

    validate_harmonics(stage.coefficients, "frequency")

    if (
        stage.stage != "pole_tide"
        or stage.diagnostics.values.attrs.get("load_ratio_applications") != 0
        or stage.convention != spec.convention
        or response.selection != spec.inputs.response
        or stage.ewh_reference.reference_frame != spec.convention.reference_frame
    ):

        raise ValueError("Re-estimation requires an unprocessed compatible pole-tide stage.")

    reference = spec.inputs.selected_ewh_reference

    if not stage.ewh_reference.load_potential.identical(reference.load_potential):

        raise ValueError("Pole stage does not use the selected elastic load potential.")

    if not np.array_equal(
        ewh_stokes_factor(stage.ewh_reference, stage.coefficients.degree),
        ewh_stokes_factor(reference, stage.coefficients.degree),
    ):

        raise ValueError("Pole stage does not use the selected elastic EWH reference.")

    elastic = response.elastic_values.sel(boundary="load", component="k", drop=True)

    if not np.array_equal(
        reference.load_potential.sel(degree=elastic.degree).values, elastic.values
    ):

        raise ValueError("Selected EWH reference differs from the response elastic load potential.")

    ratio = spectral_response(reestimation_ratio(response), stage.coefficients)
    coefficients = stage.coefficients.copy(deep=True)
    coefficients.values[:, :, 2:, :] *= ratio.sel(degree=coefficients.degree.values[2:]).values[
        :, None, :, None
    ]

    if spec.convention.mass_convention == "zero":

        coefficients.values[:, :, 0, 0] = 0

    values = stage.diagnostics.values.copy(deep=True)
    values.attrs["load_ratio_applications"] = 1
    values.attrs["ewh_response"] = "selected frequency-dependent load response"
    auxiliary = stage.diagnostics.auxiliary.copy(deep=True)
    auxiliary["reestimation_ratio"] = ratio
    diagnostics = replace(stage.diagnostics, values=values, auxiliary=auxiliary)
    validate_harmonics(coefficients, "frequency")
    return replace(stage, stage="reestimation", coefficients=coefficients, diagnostics=diagnostics)


def reestimate_batch(
    batch: SpectralBatch,
    response: ResponseBatch | None,
    geometry: FourierGeometry,
    spec: RunSpec,
) -> SpectralBatch:
    """
    Applies one load ratio to a pole-replaced block; the composing caller owns stage ordering.
    """

    validate_batch_response(batch, response, geometry, spec)
    modes = mode_indices(spec.settings.spatial.harmonic_limit)[batch.mode_start : batch.mode_stop]
    values = batch.values.copy()

    if response is not None:

        elastic = response.elastic_values.sel(boundary="load", component="k", drop=True)
        reference = spec.inputs.selected_ewh_reference

        if not np.allclose(
            reference.load_potential.sel(degree=elastic.degree).values,
            elastic.values,
            rtol=8 * np.spacing(np.float32(1)),
            atol=0,
        ):

            raise ValueError("Selected EWH reference differs from the elastic load potential.")

        ratio = reestimation_ratio(response)
        positive = modes[:, 1] >= 2
        selected = ratio.sel(degree=xr.DataArray(modes[positive, 1], dims="mode")).values
        values[int(batch.frequency_start == 0) :, positive] *= selected

    if spec.convention.mass_convention == "zero":

        values[:, modes[:, 1] == 0] = 0

    return replace(batch, values=values)
