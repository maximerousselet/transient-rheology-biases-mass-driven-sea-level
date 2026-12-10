"""
Checks the shared mantle-alpha parameter and the fixed comparison's component selection.
"""

import pytest
from sympy import I, S

from alna.parameters import ComponentParameters, SolidEarthModelParameters, SolidEarthParameters
from alna.rheological_formulas import create_rheological_expressions
from alna.tidal_comparison import ALPHA_SYMBOL, build_comparison_model


def test_shared_mantle_alpha() -> None:
    """
    Shares one physical alpha across all mantle subdivisions while retaining elastic crust.
    """

    parameters = SolidEarthParameters(
        model=SolidEarthModelParameters(
            component_parameters=ComponentParameters(transient_component=True)
        ),
        compute_partials=True,
    )
    model = build_comparison_model(parameters, alpha=0.27)
    selected = [
        layer
        for layer in model.layer_models
        if ALPHA_SYMBOL in [str(symbol) for symbol in layer.parameter_symbols.get(r"\alpha", [])]
    ]
    assert len(selected) > 5
    assert all(layer.polynomials[r"\alpha"] == [0.27] for layer in selected)
    assert all(layer.polynomials[r"\Delta"] == [0.0] for layer in selected)
    assert all(layer.polynomials[r"\tau_h"] == [0.0] for layer in selected)
    assert all(layer.polynomials[r"\omega_{m-inf}"] == [3.09e-4] for layer in selected)
    assert model.layer_models[-1].polynomials[r"\alpha"] == [1.0]
    assert model.solid_earth_parameters.compute_partials
    assert not model.solid_earth_parameters.model.component_parameters.viscous_component
    assert parameters.model.structure_parameters.i_layer_cmb is None


@pytest.mark.parametrize("alpha", [0.0, 1.0, float("nan")])
def test_invalid_comparison_alpha(alpha: float) -> None:
    """
    Rejects invalid unbounded-law exponents before model generation.
    """

    with pytest.raises(ValueError, match="strictly between"):

        build_comparison_model(SolidEarthParameters(), alpha=alpha)


def test_prescribed_constitutive_law() -> None:
    """
    Preserves bulk stiffness and signs for directly supplied dispersion and loss.
    """

    expressions = create_rheological_expressions(
        {r"\rho_0": S(2), "v_s": S(3), "v_p": S(6), r"Q_\mu": S(100)},
        units={},
        component_parameters=ComponentParameters(prescribed_attenuation=(-16, 3)),
    )
    expected_mu = 18 * (1 + (-16 + 3 * I) / 100)
    assert complex(expressions[r"\mu_{complex}"]) == pytest.approx(complex(expected_mu))
    bulk = expressions[r"\lambda_{complex}"] + S(2) / 3 * expressions[r"\mu_{complex}"]
    assert complex(bulk) == pytest.approx(48)


@pytest.mark.parametrize("viscous,transient", [(True, False), (False, True)])
def test_prescribed_component_conflict(viscous: bool, transient: bool) -> None:
    """
    Rejects ambiguous superposition of prescribed attenuation and another constitutive law.
    """

    with pytest.raises(ValueError, match="excludes other"):

        create_rheological_expressions(
            {r"\rho_0": S(2), "v_s": S(3), "v_p": S(6)},
            units={},
            component_parameters=ComponentParameters(
                prescribed_attenuation=(-16, 3),
                viscous_component=viscous,
                transient_component=transient,
            ),
        )


def test_prescribed_serialization_compatibility() -> None:
    """
    Keeps legacy frozen component dictionaries unchanged and preserves explicit attenuation.
    """

    legacy = {
        "viscous_component": False,
        "transient_component": False,
        "use_adimensionalization_tau_0": False,
    }
    assert ComponentParameters().model_dump() == legacy
    prescribed = ComponentParameters(prescribed_attenuation=(-16, 3))
    restored = ComponentParameters.model_validate_json(prescribed.model_dump_json())
    assert restored.prescribed_attenuation == (-16, 3)
