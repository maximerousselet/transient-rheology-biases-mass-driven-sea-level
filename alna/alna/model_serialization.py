"""
Defines the shared legacy numerical model representation for file and receipt publishers.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:

    from .solid_earth_model import SolidEarthNumericalModel

__all__ = ["model_payload"]


def model_payload(model: "SolidEarthNumericalModel") -> dict[str, object]:
    """
    Preserves dimensional layer bounds and all response and derivative fields.
    """

    return {
        "name": model.name,
        "layer_models": [
            layer.to_serializable(model.solid_earth_parameters.model.resolved_radius_unit)
            for layer in model.layer_models
        ],
        "solid_earth_parameters": model.solid_earth_parameters,
        "units": model.units,
        "love_numbers": model.love_numbers,
        "love_number_partials": model.love_number_partials,
    }
