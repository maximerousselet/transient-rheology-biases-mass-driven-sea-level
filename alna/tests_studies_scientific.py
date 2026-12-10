"""
Checks finite-period responses for the prescribed attenuation upper time.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.load_study_design import reference_recipe
from alna.parameters import SolidEarthParameters
from alna.studies import prepare_study, read_recipe
from alna.tidal_comparison import integrate_prescribed_attenuation


@pytest.mark.parametrize("mantle_alpha", [0.13])
def test_prescribed_upper_time_finite_periods(tmp_path: Path, mantle_alpha: float) -> None:
    """
    Solves the confirmed bounded reference at finite periods and verifies persisted responses.
    """

    root = Path(__file__).resolve().parent
    recipe = reference_recipe(
        read_recipe(root / "examples/coarse_study.json"),
        root / "solid_earth_model_profile_descriptions",
        "test",
        "finite-upper-time",
        f"PREM-VM7-3e19-reference-mantle-{str(mantle_alpha).replace('.', 'p')}",
    )
    periods = (18.6, 1000.0)
    recipe = replace(recipe, periods_years={"1": periods, "2": periods})
    study = prepare_study(recipe, tmp_path / "study")
    model = load_solid_earth_numerical_model(study.task_ids[-1], path=study.root / "models")
    model.compute_love_numbers(
        {2: np.asarray(periods)}, path=tmp_path / "results", format_name=False
    )
    reloaded = load_solid_earth_numerical_model(model.name, path=tmp_path / "results")

    for part in ("real", "imag"):

        values = reloaded.love_numbers[part][2]
        assert values.shape == (2, 3, 3) and np.isfinite(values).all()
        np.testing.assert_array_equal(model.love_numbers[part][2], values)


def test_prescribed_attenuation_convergence() -> None:
    """
    Checks conjugacy, the elastic tangent, and tighter-tolerance full-response stability.
    """

    parameters = SolidEarthParameters(compute_partials=False)
    parameters.model.structure_parameters.dynamic_term = False
    coarse = integrate_prescribed_attenuation(18.6, -61, 42, parameters)
    parameters.integration_parameters.rtol = 1e-11
    parameters.integration_parameters.atol = 1e-15
    fine = integrate_prescribed_attenuation(18.6, -61, 42, parameters)
    conjugate = integrate_prescribed_attenuation(18.6, -61, -42, parameters)
    minus = integrate_prescribed_attenuation(18.6, -0.005, 0, parameters)
    plus = integrate_prescribed_attenuation(18.6, 0.005, 0, parameters)
    np.testing.assert_allclose(coarse, fine, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(conjugate, fine.conjugate(), rtol=1e-10, atol=1e-11)
    tangent = (plus[2, 2] - minus[2, 2]) / 0.01
    np.testing.assert_allclose(tangent, -0.0006076842954838568, rtol=1e-6)
