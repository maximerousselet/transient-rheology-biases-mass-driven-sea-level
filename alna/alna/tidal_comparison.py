"""
Builds the uniform-mantle tidal comparison with a shared physical alpha derivative.
"""

from math import inf, isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .constants import LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH
from .parameters import SolidEarthParameters
from .solid_earth_model import SolidEarthModelDescription, SolidEarthNumericalModel

__all__ = ["ALPHA_SYMBOL", "build_comparison_model", "integrate_prescribed_attenuation"]

ALPHA_SYMBOL = r"\alpha^{TIDAL-MANTLE_0}"


def integrate_prescribed_attenuation(
    period_years: float,
    real: float,
    imaginary: float,
    parameters: SolidEarthParameters | None = None,
) -> NDArray[np.complex128]:
    """
    Integrates degree-two h,l,k for load,shear,potential with PREM mantle f_r,f_i.
    """

    if not all(isfinite(value) for value in (period_years, real, imaginary)) or period_years <= 0:

        raise ValueError("Period must be positive and all prescribed values finite.")

    options = SolidEarthParameters() if parameters is None else parameters.model_copy(deep=True)
    options.compute_partials = False
    options.model.component_parameters.viscous_component = False
    options.model.component_parameters.transient_component = False
    options.model.component_parameters.prescribed_attenuation = (real, imaginary)
    options.model.optional_crust_values = False
    root = LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH
    model = SolidEarthModelDescription(
        name="PREM", path=root / "elastic"
    ).generate_solid_earth_numerical_model(
        name="prescribed_attenuation", solid_earth_parameters=options
    )
    attenuation = SolidEarthModelDescription(name="PREM", path=root / "attenuation")
    attenuation.polynomials[r"Q_\mu"][-1] = [inf]
    model.merge(attenuation, name="PREM_Q_elastic_crust")
    model.compute_love_numbers(
        {2: np.asarray([period_years])}, format_name=False, save_result=False
    )
    return np.asarray(model.love_numbers["real"][2][0] + 1j * model.love_numbers["imag"][2][0])


def build_comparison_model(
    parameters: SolidEarthParameters,
    alpha: float = 0.26,
    attenuation: str = "Resovsky",
    profile_root: Path = LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH,
) -> SolidEarthNumericalModel:
    """
    Shares one mantle alpha across PREM subdivisions, retaining elastic crust and core.
    """

    if not 0 < alpha < 1:

        raise ValueError("Tidal mantle alpha must lie strictly between zero and one.")

    if parameters.model.component_parameters.viscous_component:

        raise ValueError("The tidal comparison excludes Maxwell viscosity.")

    if not parameters.model.component_parameters.transient_component:

        raise ValueError("The tidal comparison requires transient attenuation.")

    elastic = SolidEarthModelDescription(name="PREM", path=profile_root / "elastic")
    transient = SolidEarthModelDescription(name="tidal_uniform", path=profile_root / "transient")
    transient.polynomials[r"\alpha"][0] = [alpha]
    model = elastic.generate_solid_earth_numerical_model(
        name="tidal", solid_earth_parameters=parameters.model_copy(deep=True)
    )
    model.merge(
        SolidEarthModelDescription(name=attenuation, path=profile_root / "attenuation"),
        name="attenuation",
    )
    model.merge(transient, name="transient")
    model.name = "tidal"
    return model
