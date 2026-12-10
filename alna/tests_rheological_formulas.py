"""
Checks inertia selection and incompatible rheological components with synthetic models.
"""

from collections.abc import Callable
from math import exp, log, pi
from pathlib import Path
from unittest.mock import MagicMock

from numpy import asarray, complex128, errstate, load
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from pytest import MonkeyPatch, fixture, mark, raises
from scipy.integrate import quad
from sympy import Expr, Float, Matrix, S, Symbol, symbols

from alna import constants, rheological_formulas
from alna.constants import Y_I_STATE_VECTOR_LINE, lerch
from alna.intermediates import physical_profiles, save_modulus_profiles
from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.parameters import ComponentParameters
from alna.symbolic_compilation import lambdify_cse
from model_test_support import make_model


@mark.parametrize("dynamic_term", [False, True])
@mark.parametrize("viscous", [False, True])
def test_inertia_follows_structure_in_core_and_mantle(
    tmp_path: Path, dynamic_term: bool, viscous: bool
) -> None:
    """
    Structure controls acceleration in both solids regardless of mantle rheology.
    """

    model = make_model(tmp_path)
    model.solid_earth_parameters.model.structure_parameters.dynamic_term = dynamic_term
    model.solid_earth_parameters.model.component_parameters.viscous_component = viscous

    for layer in model.layer_models:

        layer.polynomials[r"\eta_m"] = [1.0e20]
        layer.parameter_symbols[r"\eta_m"] = [Symbol("viscosity")]
        layer.polynomials[r"Q_\mu"] = [100.0]
        layer.parameter_symbols[r"Q_\mu"] = [Symbol("attenuation")]

    model.create_propagators()
    omega = model.expressions.scalar_expression(r"\omega")

    for index in (0, 2):

        propagator = model.layer_models[index].propagator
        assert isinstance(propagator, Matrix)
        acceleration = propagator[1].expand().coeff(omega**2.0)
        density = model.layer_models[index].parameter_symbols[r"\rho_0"][0]
        expected = -density / model.units[r"\rho_0"] * Y_I_STATE_VECTOR_LINE[0]
        assert acceleration == (expected if dynamic_term else 0)


@mark.parametrize("viscous", [False, True])
@mark.parametrize("transient", [False, True])
@mark.parametrize("kelvin", [False, True])
@mark.parametrize("legacy", [False, True])
def test_burgers_attenuation_component_compatibility(
    monkeypatch: MonkeyPatch, viscous: bool, transient: bool, kelvin: bool, legacy: bool
) -> None:
    """
    Rejects active Burgers attenuation while preserving Maxwell and separate components.
    """

    components = ComponentParameters(
        viscous_component=viscous,
        transient_component=transient,
        use_adimensionalization_tau_0=legacy,
    )
    names = [r"\rho_0", "v_s", "v_p", r"\eta_m", r"\omega", r"Q_\mu"]

    if kelvin:

        names += [r"\eta_k", r"\mu_{k1}", "c"]

    expressions: dict[str, Expr] = {name: Symbol(name) for name in names}
    attenuation = MagicMock(return_value=Symbol("attenuation"))
    monkeypatch.setattr(rheological_formulas, "attenuation_function_computing", attenuation)

    if viscous and transient and kelvin:

        with raises(ValueError, match="Burgers Kelvin-Voigt"):

            rheological_formulas.create_rheological_expressions(expressions, {}, components)

        attenuation.assert_not_called()

    else:

        result = rheological_formulas.create_rheological_expressions(expressions, {}, components)
        assert r"\mu_{complex}" in result
        assert attenuation.call_count == int(transient)

        if transient:

            assert attenuation.call_args.kwargs["use_adimensionalization_tau_0"] is legacy


@mark.parametrize("a", [0.001, 0.01, 0.05, 0.26, 1.0])
@mark.parametrize("s", [1, 2])
def test_adaptive_lerch_at_transition(a: float, s: int) -> None:
    """
    Checks the integration branch against an independently summed convergent series.
    """

    z = -0.8j
    expected = sum(z**k / (k + a) ** s for k in range(300))
    assert_allclose(lerch(z, s, a), expected, rtol=2.0e-12, atol=1.0e-13)


@mark.parametrize("a", [0.01, 0.05, 0.26])
@mark.parametrize("z", [-1.0j, -1.0e5j, -1.0e30j])
def test_lerch_alpha_derivative(a: float, z: complex) -> None:
    """
    Retains the alpha derivative identity used by symbolic variational equations.
    """

    step = a * 1.0e-4
    finite_difference = (lerch(z, 1, a + step) - lerch(z, 1, a - step)) / (2 * step)
    assert_allclose(-lerch(z, 2, a), finite_difference, rtol=3.0e-6, atol=1.0e-12)


def test_lerch_reuses_exact_inputs(monkeypatch: MonkeyPatch) -> None:
    """
    Avoids repeating quadrature across radial steps while bounding the scalar cache.
    """

    lerch.cache_clear()
    integrate = MagicMock(wraps=constants.adaptive_lerch_integral)
    monkeypatch.setattr(constants, "adaptive_lerch_integral", integrate)
    first = lerch(-1.0j, 2, 0.01)
    assert lerch(-1.0j, 2, 0.01) == first
    assert integrate.call_count == 1
    lerch.cache_clear()


@fixture(name="compiled_transient_modulus", scope="module")
def transient_modulus_fixture() -> Callable[..., ArrayLike]:
    """
    Compiles the production bounded modulus and its alpha, Delta, and Q derivatives.
    """

    alpha, q_mu, delta, omega, cutoff, upper = symbols(
        "alpha q_mu delta omega cutoff upper", positive=True
    )
    period_unit = 925.62022
    attenuation = rheological_formulas.bounded_f_attenuation_computing(
        omega, alpha, cutoff, upper, period_unit
    )
    upper_cutoff = rheological_formulas.find_tau_m_sup(cutoff, period_unit, alpha, delta, q_mu)
    modulus = 1 + attenuation.subs(upper, upper_cutoff) / q_mu

    return lambdify_cse(
        [alpha, q_mu, delta, omega, cutoff],
        [modulus, modulus.diff(alpha), modulus.diff(delta), modulus.diff(q_mu)],
    )


def reference_transient_modulus(
    alpha: float, q_mu: float, delta: float, years: float, reciprocal_lower_time: float = 3.09e-4
) -> list[complex]:
    """
    Integrates in log time, including the moving cutoff, independently of the Lerch formula.
    """

    lower = 1.0 / reciprocal_lower_time
    total = lower**alpha + alpha * q_mu * delta / (1 + delta)
    log_upper = log(total) / alpha
    omega = 2 * pi / (years * 365.25 * 86400)

    def kernel(x: float) -> complex:
        """
        Evaluates the relaxation spectrum per unit log time.
        """

        return exp(alpha * x) / (1 + 1j * omega * exp(x))

    def integrate(log_weight: bool) -> complex:
        """
        Computes the spectrum integral or its fixed-endpoint alpha derivative.
        """

        def integrand(x: float) -> complex:
            """
            Applies the logarithmic weight for differentiation with respect to alpha.
            """

            return kernel(x) * (x if log_weight else 1.0)

        real = quad(lambda x: integrand(x).real, log(lower), log_upper, epsabs=1.0e-11)[0]
        imag = quad(lambda x: integrand(x).imag, log(lower), log_upper, epsabs=1.0e-11)[0]

        return complex(real, imag)

    integral = integrate(False)
    upper_alpha = (
        (lower**alpha * log(lower) + q_mu * delta / (1 + delta)) / total - log_upper
    ) / alpha
    upper_delta = q_mu / (1 + delta) ** 2 / total
    endpoint = kernel(log_upper)

    return [
        1 - integral / q_mu,
        -(integrate(True) + endpoint * upper_alpha) / q_mu,
        -endpoint * upper_delta / q_mu,
        integral / q_mu**2 - endpoint * delta / ((1 + delta) * total * q_mu),
    ]


@mark.parametrize("alpha", [0.01, 0.02, 0.05, 0.1, 0.26])
@mark.parametrize("q_mu,delta", [(40.0, 0.2), (300.0, 10.0)])
@mark.parametrize("years", [200 / (365.25 * 86400), 10.0, 1000.0])
@mark.parametrize("reciprocal_lower_time", [3.09e-4, 0.005])
def test_compiled_constitutive_partials(
    compiled_transient_modulus: Callable[..., ArrayLike],
    alpha: float,
    q_mu: float,
    delta: float,
    years: float,
    reciprocal_lower_time: float,
) -> None:
    """
    Checks the modulus and all three parameter derivatives, including moving upper cutoffs.
    """

    period_unit = 925.62022
    omega = 2 * pi / (years * 365.25 * 86400)
    actual = asarray(
        compiled_transient_modulus(
            alpha, q_mu, delta, omega * period_unit, reciprocal_lower_time * period_unit
        ),
        dtype=complex,
    )
    expected = reference_transient_modulus(alpha, q_mu, delta, years, reciprocal_lower_time)
    assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-11)


@mark.parametrize("reciprocal_lower_time", [3.09e-4, 0.005])
def test_reciprocal_time_is_angular_relaxation_corner(
    compiled_transient_modulus: Callable[..., ArrayLike], reciprocal_lower_time: float
) -> None:
    """
    A narrow band has equal storage loss and dissipation at angular frequency 1 / tau_l.
    """

    period_unit = 925.62022
    delta = 1.0e-5
    values = asarray(
        compiled_transient_modulus(
            0.26,
            80.0,
            delta,
            reciprocal_lower_time * period_unit,
            reciprocal_lower_time * period_unit,
        ),
        dtype=complex,
    )
    normalized_relaxation = (1 - values[0]) / (delta / (1 + delta))
    assert_allclose(normalized_relaxation, 0.5 - 0.5j, rtol=1.0e-3)


@mark.parametrize("f_l", [3.09e-4, 0.005])
def test_tidal_transition_uses_cyclic_frequency(f_l: float) -> None:
    """
    The cited tidal transition values are in Hz despite the legacy omega parameter name.
    """

    period_unit = 925.62022
    attenuation = rheological_formulas.attenuation_function_computing(
        {
            r"\alpha": S.One / 5,
            r"\Delta": S.Zero,
            r"\omega": Float(2 * pi * f_l * period_unit),
            r"\omega_{m-inf}": Float(f_l * period_unit),
            r"Q_\mu": S(80),
        },
        {"f": 1 / period_unit, "T": period_unit},
    )
    assert_allclose(complex(attenuation.evalf()), 2 / pi * log(f_l) + 1j, rtol=1.0e-12)


@mark.parametrize("alpha", [-0.2, 0.0, 0.2, 1.0, 1.2])
@mark.parametrize("delta", [-1.0, 0.0, 5.0])
def test_attenuation_regime_selection(monkeypatch: MonkeyPatch, alpha: float, delta: float) -> None:
    """
    Selects by the open alpha interval and Delta, without evaluating inactive cutoffs.
    """

    unbounded = MagicMock(return_value=Symbol("unbounded"))
    bounded = MagicMock(return_value=Symbol("bounded"))
    cutoff = MagicMock(return_value=Symbol("cutoff"))
    monkeypatch.setattr(rheological_formulas, "unbounded_f_attenuation_computing", unbounded)
    monkeypatch.setattr(rheological_formulas, "bounded_f_attenuation_computing", bounded)
    monkeypatch.setattr(rheological_formulas, "find_tau_m_sup", cutoff)
    expressions = {
        r"\alpha": Float(alpha),
        r"\Delta": Float(delta),
        r"\omega": Symbol("omega"),
        r"\omega_{m-inf}": Symbol("lower_cutoff"),
        r"Q_\mu": Symbol("quality"),
    }
    result = rheological_formulas.attenuation_function_computing(expressions, {"f": 0.5, "T": 2.0})
    active = 0 < alpha < 1 and delta >= 0
    expected = Symbol("unbounded" if delta == 0 else "bounded") if active else S.Zero
    assert result == expected
    assert cutoff.call_count == int(active and delta > 0)
    assert bounded.call_count == int(active and delta > 0)


def test_symbolic_attenuation_regimes_and_derivatives() -> None:
    """
    Substitutes actual symbolic laws safely at regime boundaries and preserves branch derivatives.
    """

    alpha, delta, omega = symbols("alpha delta omega", real=True)
    expressions = {
        r"\alpha": alpha,
        r"\Delta": delta,
        r"\omega": omega,
        r"\omega_{m-inf}": S.One,
        r"Q_\mu": S(80),
    }
    units = {"f": 0.5, "T": 2.0}
    attenuation = rheological_formulas.attenuation_function_computing(expressions, units)
    unbounded = rheological_formulas.unbounded_f_attenuation_computing(
        omega / (2 * pi), alpha, units["f"], S.One
    )
    assert attenuation.xreplace({delta: S.Zero, alpha: Float(0.2)}) == unbounded.xreplace(
        {alpha: Float(0.2)}
    )
    assert attenuation.diff(delta).xreplace({delta: S.Zero, alpha: Float(0.2)}) == 0
    assert attenuation.diff(alpha).xreplace({delta: S.Zero, alpha: Float(0.2)}) == unbounded.diff(
        alpha
    ).xreplace({alpha: Float(0.2)})

    for alpha_value, delta_value in [
        (0, 0),
        (0, 5),
        (1, 0),
        (1, 5),
        (-1, 5),
        (0.2, -1),
    ]:

        assert attenuation.xreplace({alpha: Float(alpha_value), delta: Float(delta_value)}) == 0

    selected = attenuation.xreplace({alpha: Float(0.2), delta: S(5), omega: S(1)})
    assert complex(selected.evalf()).imag > 0
    assert attenuation.diff(delta).xreplace({alpha: Float(0.2), delta: S(5)}).is_zero is not True


def test_compiled_automatic_attenuation_boundaries() -> None:
    """
    Evaluates runtime regime changes and derivatives without singular inactive branches.
    """

    alpha, delta, omega = symbols("alpha delta omega", real=True)
    attenuation = rheological_formulas.attenuation_function_computing(
        {
            r"\alpha": alpha,
            r"\Delta": delta,
            r"\omega": omega,
            r"\omega_{m-inf}": S.One,
            r"Q_\mu": S(80),
        },
        {"f": 0.5, "T": 2.0},
    )
    compiled = lambdify_cse(
        [alpha, delta, omega],
        [attenuation, attenuation.diff(alpha), attenuation.diff(delta)],
    )

    with errstate(all="raise"):

        for alpha_value, delta_value in [
            (0, 0),
            (0, 5),
            (1, 0),
            (1, 5),
            (-1, 5),
            (0.2, -1),
        ]:

            assert_allclose(asarray(compiled(alpha_value, delta_value, 1.0)), [0, 0, 0], atol=0)

        for delta_value in (0.0, 5.0):

            actual = asarray(compiled(0.2, delta_value, 1.0), dtype=complex)
            expected = [
                complex(
                    expression.xreplace(
                        {alpha: Float(0.2), delta: Float(delta_value), omega: S.One}
                    ).evalf()
                )
                for expression in (
                    attenuation,
                    attenuation.diff(alpha),
                    attenuation.diff(delta),
                )
            ]
            assert_allclose(actual, expected, rtol=1.0e-10, atol=1.0e-12)


@mark.parametrize("alpha,delta", [(0.0, 5.0), (1.0, 5.0), (0.2, -1.0), (0.2, 0.0), (0.2, 5.0)])
def test_model_preprocessing_selects_attenuation(
    tmp_path: Path, alpha: float, delta: float
) -> None:
    """
    Applies profile coefficients through production layer preprocessing and unit conversion.
    """

    model = make_model(tmp_path)
    model.solid_earth_parameters.model.component_parameters.transient_component = True
    mantle = model.layer_models[-1]
    values = {
        r"\alpha": alpha,
        r"\Delta": delta,
        r"Q_\mu": 80.0,
        r"\omega_{m-inf}": 3.09e-4,
    }

    for name, value in values.items():

        mantle.polynomials[name] = [value]
        mantle.parameter_symbols[name] = [Symbol(name + "_mantle")]

    model.create_propagators()
    mu = model.expressions.scalar_expression(r"\mu")
    elastic = model.expressions.scalar_expression(r"\mu_0")
    omega = model.expressions.scalar_expression(r"\omega")
    correction = model.expressions.evaluate((mu - elastic) / elastic)
    assert isinstance(correction, Expr)
    actual = complex(correction.xreplace({omega: S(1)}).evalf())

    if alpha in (0.0, 1.0) or delta < 0:

        assert actual == 0

    elif delta == 0:

        expected = (
            rheological_formulas.unbounded_f_attenuation_computing(
                S.One / (2 * pi),
                Float(alpha),
                model.units["f"],
                Float(values[r"\omega_{m-inf}"] / model.units["f"]),
            )
            / 80
        )
        assert_allclose(actual, complex(expected.evalf()), rtol=1.0e-12)

    else:

        assert_allclose(
            actual,
            reference_transient_modulus(
                alpha, 80.0, delta, 2 * pi * model.units["T"] / (365.25 * 86400)
            )[0]
            - 1,
            rtol=1.0e-10,
            atol=1.0e-12,
        )
        derivative = model.expressions.evaluate(mu.diff(mantle.parameter_symbols[r"\Delta"][0]))
        assert isinstance(derivative, Expr)
        assert complex(derivative.xreplace({omega: S.One}).evalf()) != 0


def test_varying_transient_profiles(
    compiled_transient_modulus: Callable[..., ArrayLike], monkeypatch: MonkeyPatch
) -> None:
    """
    Recomputes changing profiles accurately and reuses only identical spectral inputs.
    """

    lerch.cache_clear()
    integrate = MagicMock(wraps=constants.adaptive_lerch_integral)
    monkeypatch.setattr(constants, "adaptive_lerch_integral", integrate)
    outputs: list[NDArray[complex128]] = []

    for x in (0.55, 0.7, 0.98):

        alpha, q_mu, delta = 0.04 + 0.02 * x, 60 + 40 * x, 4 + 2 * x
        cutoff = 3.09e-4 * (1 + 0.1 * x)
        actual = asarray(
            compiled_transient_modulus(
                alpha,
                q_mu,
                delta,
                2 * pi / (100 * 365.25 * 86400) * 925.62022,
                cutoff * 925.62022,
            ),
            dtype=complex,
        )
        expected = reference_transient_modulus(alpha, q_mu, delta, 100, cutoff)
        assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-11)
        outputs.append(actual)

    assert integrate.call_count >= 3
    calls = integrate.call_count
    x = 0.55
    repeated = asarray(
        compiled_transient_modulus(
            0.04 + 0.02 * x,
            60 + 40 * x,
            4 + 2 * x,
            2 * pi / (100 * 365.25 * 86400) * 925.62022,
            3.09e-4 * (1 + 0.1 * x) * 925.62022,
        ),
        dtype=complex,
    )
    assert_allclose(repeated, outputs[0], rtol=0, atol=0)
    assert integrate.call_count == calls
    lerch.cache_clear()


@mark.parametrize("viscous", [False, True])
def test_reference_modulus_export(tmp_path: Path, viscous: bool) -> None:
    """
    Checks dimensionless depth profiles against the independent elastic/Maxwell formula.
    """

    model = make_model(tmp_path)
    model.solid_earth_parameters.model.component_parameters.viscous_component = viscous

    for layer in model.layer_models:

        layer.polynomials[r"\eta_m"] = [1.0e20]
        layer.parameter_symbols[r"\eta_m"] = [Symbol("viscosity")]
        layer.polynomials[r"Q_\mu"] = [100.0]
        layer.parameter_symbols[r"Q_\mu"] = [Symbol("attenuation")]

    directory = tmp_path / "diagnostics"
    save_modulus_profiles(model, asarray([1.0, 10.0]), directory, samples_per_layer=3)
    paths = list(directory.glob("modulus-layer-*.npz"))
    assert len(paths) == 1

    with load(paths[0], allow_pickle=False) as saved:

        layer = model.layer_models[-1]
        mu0 = layer.polynomials[r"\rho_0"][0] * layer.polynomials["v_s"][0] ** 2
        argument = 1j * saved["omega_rad_s"] * 1e20
        expected = argument / (mu0 + argument) if viscous else argument * 0 + 1
        assert_allclose(saved["mu_over_mu0"], expected[:, None] * asarray([[1, 1, 1]]), rtol=1e-6)
        assert_allclose(asarray(saved["depth_m"])[-1], 0)
    profiles = physical_profiles(model, samples_per_layer=3)
    assert len(profiles) == 1
    assert_allclose(profiles[0][2]["mu_pa"], mu0)
    assert_allclose(profiles[0][2]["q_mu"], 100)
    assert_allclose(profiles[0][2]["eta_pa_s"], 1e20)


@mark.parametrize("legacy", [False, True])
def test_reference_time_cutoff_and_complex_response(legacy: bool) -> None:
    """
    Matches dimensional quadrature and the old cutoff with the selected reference time.
    """

    period_unit = 925.6202200831755
    tau_0 = period_unit if legacy else 1.0
    alpha, delta, q_mu = 0.26, 5.0, 80.0
    lower = 1 / 3.09e-4
    upper = (lower**alpha + alpha * q_mu * tau_0**alpha * delta / (1 + delta)) ** (1 / alpha)
    omega = 2 * pi / (10 * 31557600)
    expressions: dict[str, Expr] = {
        name: Symbol(name, positive=True)
        for name in (r"\alpha", r"\Delta", r"Q_\mu", r"\omega", r"\omega_{m-inf}")
    }
    attenuation = rheological_formulas.attenuation_function_computing(
        expressions, {"T": period_unit, "f": 1 / period_unit}, legacy
    ).subs(
        {
            expressions[r"\alpha"]: alpha,
            expressions[r"\Delta"]: delta,
            expressions[r"Q_\mu"]: q_mu,
            expressions[r"\omega"]: omega * period_unit,
            expressions[r"\omega_{m-inf}"]: period_unit / lower,
        }
    )
    reference = -quad(
        lambda value: (exp(value) / tau_0) ** alpha / (1 + 1j * omega * exp(value)),
        log(lower),
        log(upper),
        complex_func=True,
    )[0]
    assert_allclose(complex(attenuation.evalf()), reference, rtol=1e-10)
    cutoff = rheological_formulas.find_tau_m_sup(
        Float(period_unit / lower), period_unit, Float(alpha), Float(delta), Float(q_mu), tau_0
    )
    assert_allclose(float(cutoff) * period_unit, upper, rtol=1e-12)

    if legacy:

        old_cutoff = ((period_unit / lower) ** (-alpha) + alpha * q_mu * delta / (1 + delta)) ** (
            1 / alpha
        )
        assert_allclose(float(cutoff), old_cutoff, rtol=1e-12)


@mark.parametrize("delta", [-1.0, 0.0, 5.0])
@mark.parametrize("period_unit", [1.0, 800.0])
@mark.parametrize("reference_time", [False, True])
def test_prescribed_upper_time_quadrature(
    delta: float, period_unit: float, reference_time: bool
) -> None:
    """
    Checks the prescribed endpoint against dimensional quadrature independently of Delta.
    """

    alpha, upper, lower = 0.2, 1e5 * 365.25 * 86400, 1 / 3.09e-4
    omega_si = 2 * pi / (100 * 365.25 * 86400)
    tau_0 = period_unit if reference_time else 1.0
    attenuation = rheological_formulas.attenuation_function_computing(
        {
            r"\alpha": Float(alpha),
            r"\Delta": Float(delta),
            r"\tau_h": Float(upper / period_unit),
            r"\omega": Float(omega_si * period_unit),
            r"\omega_{m-inf}": Float(period_unit / lower),
            r"Q_\mu": S(80),
        },
        {"f": 1 / period_unit, "T": period_unit},
        reference_time,
    )

    def kernel(log_time: float) -> complex:
        """
        Integrates the dimensional spectrum per unit log relaxation time.
        """

        time = exp(log_time)
        return (time / tau_0) ** alpha / (1 + 1j * omega_si * time)

    integral = complex(
        quad(lambda value: kernel(value).real, log(lower), log(upper))[0],
        quad(lambda value: kernel(value).imag, log(lower), log(upper))[0],
    )
    assert_allclose(complex(attenuation.evalf()), -integral, rtol=1e-10)


def test_prescribed_upper_time_symbolic_priority() -> None:
    """
    Retains Delta fallback, alpha boundaries and derivatives for symbolic upper-time profiles.
    """

    alpha, delta, upper = symbols("alpha delta upper", real=True)
    expressions = {
        r"\alpha": alpha,
        r"\Delta": delta,
        r"\tau_h": upper,
        r"\omega": S.One,
        r"\omega_{m-inf}": S.One,
        r"Q_\mu": S(80),
    }
    units = {"f": 0.5, "T": 2.0}
    attenuation = rheological_formulas.attenuation_function_computing(expressions, units)
    legacy = rheological_formulas.attenuation_function_computing(
        {name: value for name, value in expressions.items() if name != r"\tau_h"}, units
    )

    for delta_value in (S.Zero, S(5)):

        selection = {alpha: S.One / 5, delta: delta_value, upper: S.Zero}
        assert_allclose(
            complex(attenuation.xreplace(selection).evalf()),
            complex(legacy.xreplace(selection).evalf()),
            rtol=1e-12,
        )
    fixed = attenuation.xreplace({upper: S(10), alpha: S.One / 5})
    assert delta not in fixed.free_symbols
    without_delta = {name: value for name, value in expressions.items() if name != r"\Delta"}
    assert (
        rheological_formulas.attenuation_function_computing(without_delta, units).xreplace(
            {upper: S(10), alpha: S.One / 5}
        )
        == fixed
    )
    assert attenuation.diff(delta).xreplace({upper: S(10), alpha: S.One / 5}) == 0
    assert attenuation.diff(upper).xreplace({upper: S(10), alpha: S.One / 5}) != 0
    compiled = lambdify_cse([alpha, delta, upper], [attenuation, attenuation.diff(alpha)])

    with errstate(all="raise"):

        for boundary in (0, 1):

            assert_allclose(asarray(compiled(boundary, 0, 10)), [0, 0], atol=0)

        for selected_upper in (0, 10):

            expected = [
                complex(
                    expression.xreplace(
                        {alpha: S.One / 5, delta: S.Zero, upper: S(selected_upper)}
                    ).evalf()
                )
                for expression in (attenuation, attenuation.diff(alpha))
            ]
            assert_allclose(asarray(compiled(0.2, 0, selected_upper)), expected, rtol=1e-10)


@mark.parametrize("upper_seconds", [0.0, 3155760000000.0])
def test_prescribed_upper_time_layer_preprocessing(tmp_path: Path, upper_seconds: float) -> None:
    """
    Carries dimensional upper-time coefficients through layer construction and serialization.
    """

    model = make_model(tmp_path)
    model.solid_earth_parameters.model.component_parameters.transient_component = True
    mantle = model.layer_models[-1]
    values = {
        r"\alpha": 0.2,
        r"\Delta": 0.0,
        r"\tau_h": upper_seconds,
        r"Q_\mu": 80.0,
        r"\omega_{m-inf}": 3.09e-4,
    }

    for name, value in values.items():

        mantle.polynomials[name] = [value]
        mantle.parameter_symbols[name] = [Symbol(name + "_mantle")]

    model.create_propagators()
    omega = model.expressions.scalar_expression(r"\omega")
    elastic = model.expressions.scalar_expression(r"\mu_0")
    correction = model.expressions.evaluate(
        (model.expressions.scalar_expression(r"\mu") - elastic) / elastic
    )
    assert isinstance(correction, Expr)
    scaled: dict[str, Expr] = {
        name: Float(value / model.units.get(name, 1.0)) for name, value in values.items()
    }
    scaled[r"\omega"] = S.One
    expected = rheological_formulas.attenuation_function_computing(scaled, model.units) / 80
    assert_allclose(
        complex(correction.xreplace({omega: S.One}).evalf()), complex(expected.evalf()), rtol=1e-12
    )
    assert model.units[r"\tau_h"] == model.units["T"]
    model.save(path=tmp_path)
    reloaded = load_solid_earth_numerical_model(model.name, path=tmp_path)
    assert reloaded.layer_models[-1].polynomials[r"\tau_h"] == [upper_seconds]
    assert reloaded.units[r"\tau_h"] == model.units["T"]

    # Rebuilding after removing an optional coefficient must restore legacy selection.
    del mantle.polynomials[r"\tau_h"]
    del mantle.parameter_symbols[r"\tau_h"]
    model.create_propagators()
    legacy = model.expressions.evaluate(
        (
            model.expressions.scalar_expression(r"\mu")
            - model.expressions.scalar_expression(r"\mu_0")
        )
        / model.expressions.scalar_expression(r"\mu_0")
    )
    assert isinstance(legacy, Expr)
    del scaled[r"\tau_h"]
    expected_legacy = rheological_formulas.attenuation_function_computing(scaled, model.units) / 80
    assert_allclose(
        complex(legacy.xreplace({omega: S.One}).evalf()),
        complex(expected_legacy.evalf()),
        rtol=1e-12,
    )
