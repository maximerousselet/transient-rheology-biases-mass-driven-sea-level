"""
Exports the implemented complex shear-modulus ratio on layer-resolved mantle depth samples.
"""

from pathlib import Path

import numpy as np
from sympy import Expr, Float, S, Symbol

from .constants import SECONDS_PER_YEAR
from .rheological_formulas import create_rheological_expressions
from .solid_earth_model import SolidEarthNumericalModel
from .study_records import atomic_json
from .sub_models import LayerModel
from .symbolic_compilation import lambdify_cse

__all__ = ["save_modulus_profiles", "modulus_ratio", "physical_profiles"]


def physical_profiles(
    model: SolidEarthNumericalModel, samples_per_layer: int = 33
) -> tuple[tuple[str, np.ndarray, dict[str, np.ndarray]], ...]:
    """
    Samples physical mantle shear modulus (Pa), attenuation and viscosity (Pa s) on native layers.
    """

    if samples_per_layer < 2:

        raise ValueError("Physical profiles require at least two points per layer.")

    radius_unit = model.solid_earth_parameters.model.resolved_radius_unit
    surface = model.layer_models[-1].r_sup * radius_unit
    _, cmb = model.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
    profiles = []

    for layer in model.layer_models[cmb:]:

        radii = np.linspace(layer.r_inf, layer.r_sup, samples_per_layer)
        values = {
            name: np.polynomial.polynomial.polyval(radii, coefficients)
            for name, coefficients in layer.polynomials.items()
        }
        profiles.append(
            (
                layer.name,
                (surface - radii * radius_unit) / 1000,
                {
                    "mu_pa": values[r"\rho_0"] * values["v_s"] ** 2,
                    "q_mu": values[r"Q_\mu"],
                    "eta_pa_s": values[r"\eta_m"],
                },
            )
        )

    return tuple(profiles)


def save_modulus_profiles(
    model: SolidEarthNumericalModel,
    periods_years: np.ndarray,
    directory: Path,
    samples_per_layer: int = 33,
) -> None:
    """
    Saves mantle and lithosphere ratios at every period, retaining both sides of discontinuities.
    """

    if (
        periods_years.ndim != 1
        or not periods_years.size
        or not np.isfinite(periods_years).all()
        or np.any(periods_years <= 0)
        or samples_per_layer < 2
    ):

        raise ValueError("Require positive finite periods and at least two layer samples.")

    directory.mkdir(parents=True, exist_ok=False)
    model.create_propagators()
    _, cmb = model.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
    radius_unit = model.units["R"]
    surface = model.layer_models[-1].r_sup * radius_unit
    frequency = 1 / (periods_years * SECONDS_PER_YEAR)

    for index, layer in enumerate(model.layer_models[cmb:], cmb):

        radii = np.linspace(layer.r_inf, layer.r_sup, samples_per_layer)
        values = modulus_ratio(model, layer, radii, frequency)

        if not np.isfinite(values).all():

            raise ValueError(f"Nonfinite modulus ratios in layer {layer.name}.")

        np.savez(
            directory / f"modulus-layer-{index:03d}.npz",
            depth_m=surface - radii * radius_unit,
            radius_m=radii * radius_unit,
            frequency_hz=frequency,
            omega_rad_s=2 * np.pi * frequency,
            periods_years=periods_years,
            mu_over_mu0=values,
            layer=np.asarray(layer.name),
        )

    atomic_json(
        directory / "metadata.json",
        {
            "schema": "alna.modulus-profiles/v1",
            "model": model.name,
            "scope": "mantle and lithosphere; cores excluded",
            "ratio": "implemented complex shear modulus / unrelaxed elastic modulus; dimensionless",
            "dimensions": ["frequency", "depth"],
            "samples_per_layer": samples_per_layer,
            "boundaries": "both one-sided values retained at shared radii",
            "depth_units": "m below model surface",
        },
    )


def modulus_ratio(
    model: SolidEarthNumericalModel,
    layer: LayerModel,
    radii: np.ndarray,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    """
    Evaluates the same nondimensional rheological expressions used by the propagator.
    """

    x = Symbol("x")
    omega = Symbol(r"\omega")
    expressions: dict[str, Expr] = {"x": x, r"\omega": omega}
    expressions.update(
        {
            name: sum(
                (
                    Float(value / model.units.get(name, 1.0)) * x**power
                    for power, value in enumerate(coefficients)
                ),
                S.Zero,
            )
            for name, coefficients in layer.polynomials.items()
        }
    )
    rheology = create_rheological_expressions(
        expressions, model.units, model.solid_earth_parameters.model.component_parameters
    )
    ratio = lambdify_cse([x, omega], rheology[r"\mu_{complex}"] / rheology[r"\mu_0"])
    return np.array(
        [
            [
                complex(np.asarray(ratio(radius, 2 * np.pi * hz / model.units["f"])))
                for radius in radii
            ]
            for hz in frequencies_hz
        ],
        dtype=np.complex64,
    )
