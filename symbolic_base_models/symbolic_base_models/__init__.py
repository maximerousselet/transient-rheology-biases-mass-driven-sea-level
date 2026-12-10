"""
Symbolic models and numerical utilities for scientific computing.
"""

from enum import Enum

from . import execution
from .database import load_base_model, load_complex_array, save_base_model, save_complex_array
from .paths import (
    DATA_PATH,
    FIGURES_PATH,
    MODELS,
    SOLID_EARTH_MODEL_PROFILES,
    TEST_PATH,
    SolidEarthModelPart,
    output_directory,
    validate_output_directory,
)
from .runge_kutta_scheme import adaptive_runge_kutta_45, non_adaptive_runge_kutta_45
from .signal import SteadyStateSignalParameters, build_steady_state_regime_signal, lagrange_order4
from .symbolic import (
    evaluate_terminal_parameters,
    fixed_timestep_integrator,
    partial_symbols,
    variation_equation,
    vector_variation_equation,
)


class Direction(Enum):
    """
    Love numbers directions.
    """

    VERTICAL = 0
    TANGENTIAL = 1
    POTENTIAL = 2


class BoundaryCondition(Enum):
    """
    Love numbers boundary conditions.
    """

    LOAD = 0
    SHEAR = 1
    POTENTIAL = 2


# Earth mean radius (m).
EARTH_RADIUS = 6.371e6

__all__ = [
    "execution",
    "load_base_model",
    "load_complex_array",
    "save_base_model",
    "save_complex_array",
    "DATA_PATH",
    "MODELS",
    "SOLID_EARTH_MODEL_PROFILES",
    "FIGURES_PATH",
    "TEST_PATH",
    "output_directory",
    "validate_output_directory",
    "SolidEarthModelPart",
    "adaptive_runge_kutta_45",
    "non_adaptive_runge_kutta_45",
    "SteadyStateSignalParameters",
    "build_steady_state_regime_signal",
    "lagrange_order4",
    "evaluate_terminal_parameters",
    "fixed_timestep_integrator",
    "partial_symbols",
    "variation_equation",
    "vector_variation_equation",
    "Direction",
    "BoundaryCondition",
    "EARTH_RADIUS",
]
