"""
Provides the ALNA numerical APIs used by the rheology study.
"""

from alna import collections, studies
from alna.constants import SECONDS_PER_YEAR, SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH
from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.parameters import ComponentParameters, SolidEarthParameters
from alna.solid_earth_model import SolidEarthModelDescription, SolidEarthNumericalModel

__all__ = [
    "collections",
    "studies",
    "SECONDS_PER_YEAR",
    "SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH",
    "load_solid_earth_numerical_model",
    "ComponentParameters",
    "SolidEarthParameters",
    "SolidEarthModelDescription",
    "SolidEarthNumericalModel",
]
