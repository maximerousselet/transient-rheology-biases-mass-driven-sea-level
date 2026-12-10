"""
Defines a large function taking care of preprocessing when loading a solid Earth numerical model.
"""

from pathlib import Path
from typing import Optional

from numpy import array, inf
from pydantic import TypeAdapter
from sympy import Symbol

from symbolic_base_models import load_base_model

from .parameters import SolidEarthParameters
from .solid_earth_model import SOLID_EARTH_NUMERICAL_MODELS_PATH, SolidEarthNumericalModel
from .sub_models import LayerModel, SerializedLayerModel, SerializedLoveNumbers


class SerializedNumericalModel(SerializedLoveNumbers):
    """
    Describes the JSON representation written by a numerical model.
    """

    name: str
    layer_models: list[SerializedLayerModel]
    solid_earth_parameters: SolidEarthParameters
    units: dict[str, float]


SERIALIZED_NUMERICAL_MODEL = TypeAdapter(SerializedNumericalModel)
NUMERIC_POLYNOMIAL = TypeAdapter(list[int | float])


def load_solid_earth_numerical_model(
    name: str,
    path: Path = SOLID_EARTH_NUMERICAL_MODELS_PATH,
    force_transient: Optional[bool] = None,
    force_viscous: Optional[bool] = None,
) -> SolidEarthNumericalModel:
    """
    Loads dimensional model JSON into layers with normalized bounds and symbolic parameters.
    """

    return numerical_model_from_content(
        load_base_model(name=name, path=path), force_transient, force_viscous
    )


def numerical_model_from_content(
    content: object,
    force_transient: Optional[bool] = None,
    force_viscous: Optional[bool] = None,
) -> SolidEarthNumericalModel:
    """
    Reconstructs a dimensional serialized model from already consumed input bytes.
    """

    loaded_content = SERIALIZED_NUMERICAL_MODEL.validate_python(content)
    love_numbers = loaded_content["love_numbers"]
    love_number_partials = loaded_content["love_number_partials"]
    radius_unit = loaded_content["solid_earth_parameters"].model.resolved_radius_unit
    solid_earth_numerical_model = SolidEarthNumericalModel(
        name=loaded_content["name"],
        layer_models=[
            LayerModel(
                r_inf=layer_model["r_inf"] / radius_unit,
                r_sup=layer_model["r_sup"] / radius_unit,
                name=layer_model["name"],
            )
            for layer_model in loaded_content["layer_models"]
        ],
        solid_earth_parameters=loaded_content["solid_earth_parameters"],
        units=loaded_content["units"],
        love_numbers={
            part: {
                n: array(object=love_numbers_tab)
                for n, love_numbers_tab in love_numbers_part.items()
            }
            for part, love_numbers_part in love_numbers.items()
        },
        love_number_partials={
            part: {
                parameter: {
                    n: array(object=love_number_partials_tab)
                    for n, love_number_partials_tab in partials.items()
                }
                for parameter, partials in love_number_partials_part.items()
            }
            for part, love_number_partials_part in love_number_partials.items()
        },
    )

    for i_layer, layer_model in enumerate(loaded_content["layer_models"]):

        solid_earth_numerical_model.layer_models[i_layer].polynomials = {
            parameter: (
                [inf] if "inf" in polynomial else NUMERIC_POLYNOMIAL.validate_python(polynomial)
            )
            for parameter, polynomial in layer_model["polynomials"].items()
        }
        solid_earth_numerical_model.layer_models[i_layer].parameter_symbols = {
            quantity: [Symbol(parameter) for parameter in polynomial]
            for quantity, polynomial in layer_model["parameter_symbols"].items()
        }

    model = solid_earth_numerical_model.solid_earth_parameters.model

    if force_transient is not None:

        model.component_parameters.transient_component = force_transient

    if force_viscous is not None:

        model.component_parameters.viscous_component = force_viscous

    solid_earth_numerical_model.solid_earth_parameters.model = model

    return solid_earth_numerical_model
