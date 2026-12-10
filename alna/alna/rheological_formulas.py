"""
Formulas involving rheological constants.
"""

from numpy import array, ndarray, pi
from sympy import (
    And,
    DotProduct,
    Dummy,
    Eq,
    Expr,
    Float,
    I,
    Matrix,
    MutableDenseMatrix,
    Piecewise,
    S,
    exp_polar,
    integrate,
    log,
)
from sympy import pi as sympy_pi
from sympy import symbols

from .parameters import DEFAULT_COMPONENT_PARAMETERS, ComponentParameters


def mu_0_computing(rho_0: Expr, v_s: Expr) -> Expr:
    """
    Computes real elastic modulus mu given density rho_0 and S wave speed v_s.
    """

    return rho_0 * v_s**2


def lambda_0_computing(rho_0: Expr, v_p: Expr, mu_0: Expr) -> Expr:
    """
    Computes real elastic modulus lambda given density rho_0, P wave speed v_p and real elastic
    modulus mu.
    """

    return rho_0 * v_p**2 - 2 * mu_0


def g_0_computing(x: Expr, rho_0: Expr, g_0_inf: Expr = S.Zero, x_inf: float = 0.0) -> Expr:
    """
    Integrates the internal mass GM to get gravitational acceleration g.
    Assumes the nondimensionalization results in pi * G = 1.
    """

    upper_integral: Expr = 4 * integrate(rho_0 * x**2, (x, x_inf, x))
    lower_integral: Expr = x**2 * g_0_inf

    return (upper_integral + lower_integral.xreplace(rule={x: x_inf})) / x**2


def mu_k_computing(mu_k1: Expr, c: Expr, mu_0: Expr) -> Expr:
    """
    Computes Kelvin's equivalent elastic modulus given the parameters mu_{k1}, c, and real elastic
    modulus mu_0.
    """

    return mu_k1 + c * mu_0


def characteristic_pulsation_computing(mu: Expr, eta: Expr) -> Expr:
    """
    Computes characteristic frequency value given the real elastic modulus mu and viscosity eta.
    """

    return mu / eta


def m_prime_computing(maxwell_characteristic_pulsation: Expr, omega: Expr) -> Expr:
    """
    Computes m' transfert function value given the Maxwell's characteristic frequency and pulsation
    value omega.
    """

    return maxwell_characteristic_pulsation / (maxwell_characteristic_pulsation + omega * I)


def b_computing(
    maxwell_characteristic_pulsation: Expr,
    kelvin_characteristic_pulsation: Expr,
    burgers_characteristic_pulsation: Expr,
    omega: Expr,
) -> Expr:
    """
    Computes b transfert function value given the Maxwell's, Kelvin's and Burgers characteristic
    frequencies and pulsation value omega.
    """

    return (omega * I * burgers_characteristic_pulsation) / (
        (omega * I + kelvin_characteristic_pulsation)
        * (omega * I + maxwell_characteristic_pulsation)
    )


def unbounded_f_attenuation_computing(
    frequency: Expr, alpha: Expr, frequency_unit: float, omega_m_inf: Expr
) -> Expr:
    """
    Computes the unbounded (short-term approximation) attenuation function f using parameters
    omega_m_inf and alpha. Both frequencies are cyclic frequencies scaled by units["f"].
    The legacy omega_m_inf name denotes the tidal cutoff in Hz before scaling.
    """

    f_0 = 1.0  # Hz.
    f_l = omega_m_inf  # Legacy API name; scaled cyclic transition frequency.

    return Piecewise(
        (
            2.0 / pi * log((frequency * frequency_unit) / f_0) + 1.0j,
            frequency >= f_l,
        ),
        (
            2.0 / pi * (log(f_l * frequency_unit) + 1 / alpha * (1 - (f_l / frequency) ** alpha))
            + 1j * (f_l / frequency) ** alpha,
            True,
        ),
    )


def find_tau_m_sup(
    omega_m_inf: Expr,
    period_unit: float,
    alpha: Expr,
    delta: Expr,
    q_mu: Expr,
    tau_0: float = 1.0,
) -> Expr:
    """
    Computes the upper relaxation time from the prescribed relaxed-modulus amplitude.
    The legacy omega_m_inf argument is s_l = 1 / tau_l, scaled by 1 / period_unit.
    It is a reciprocal relaxation time, not the cited tidal model's cyclic transition frequency.
    Reference time tau_0 is dimensional seconds.
    """

    frequency_unit = 1 / period_unit
    s_l = omega_m_inf

    return (
        (s_l * frequency_unit) ** (-alpha) + alpha * q_mu * tau_0**alpha * delta / (delta + 1)
    ) ** (1.0 / alpha) / period_unit


def upper_relaxation_time(
    upper_time: Expr,
    omega_m_inf: Expr,
    period_unit: float,
    alpha: Expr,
    delta: Expr,
    q_mu: Expr,
    tau_0: float = 1.0,
) -> Expr:
    """
    Gives positive prescribed scaled time priority over the Delta-derived upper endpoint.
    """

    if (upper_time > 0) == S.true:

        return upper_time

    derived = find_tau_m_sup(omega_m_inf, period_unit, alpha, delta, q_mu, tau_0)
    # Keep the positive endpoint outside Piecewise for eager NumPy branch evaluation.
    return upper_time + Piecewise((S.Zero, upper_time > 0), (derived - upper_time, True))


def rewrite_alpha_integral(expression: Expr) -> Expr:
    """
    Needed to rewrite the automatically derived expresison from sympy.
    """

    rewritten = expression.xreplace(rule={exp_polar(3 * I * sympy_pi / 2): -I}).simplify()

    if not isinstance(rewritten, Expr):

        raise TypeError("The rewritten attenuation integral must be a scalar expression.")

    return rewritten


def bounded_f_attenuation_computing(
    omega: Expr,
    alpha: Expr,
    omega_m_inf: Expr,
    tau_m_sup: Expr,
    period_unit: float,
    tau_0: float = 1.0,
) -> Expr:
    """
    Computes bounded attenuation using scaled angular forcing frequency omega.
    Legacy arguments omega_m_inf and tau_m_sup denote s_l = 1 / tau_l and tau_h.
    The reciprocal relaxation rate s_l is not a cyclic frequency; no 2*pi enters tau_l = 1/s_l.
    Reference time tau_0 is dimensional seconds, including when period_unit is selected.
    """

    frequency_unit = 1 / period_unit
    tau, omega_si_symbol, upper_time_symbol = symbols(r"\tau \omega_{SI} \tau_{h-SI}")
    s_l = omega_m_inf
    tau_l = 1 / s_l
    tau_h = tau_m_sup

    if alpha == 1 or tau_l == tau_h:

        return S.Zero

    integral = rewrite_alpha_integral(
        expression=integrate(
            (tau / tau_0) ** alpha / (1 + I * omega_si_symbol * tau) / tau,
            (tau, tau_l * period_unit, upper_time_symbol),
        ),
    ).xreplace(
        rule={omega_si_symbol: omega * frequency_unit, upper_time_symbol: tau_h * period_unit}
    )

    if not isinstance(integral, Expr):

        raise TypeError("The attenuation integral must be a scalar expression.")

    return -integral


def delta_mu_computing(mu_0: Expr, q_mu: Expr, f_attenuation: Expr) -> Expr:
    """
    Computes the complex frequency dependent anelastic shear modulus deviation from elasticity.
    """

    return (mu_0 / q_mu) * f_attenuation


def mu_computing(mu: Expr, m_prime: Expr, b: Expr) -> Expr:
    """
    Computes the complex analog mu value from available profiles.
    Beware mu should be mu_0 + delta_mu, and m_prime and b viscoelastic transfert functions should
    have been computed using mu and not mu_0.
    """

    return mu * (1 - m_prime) / (1 + b)


def attenuation_function_computing(
    expressions: dict[str, Expr],
    units: dict[str, float],
    use_adimensionalization_tau_0: bool = False,
) -> Expr:
    """
    Selects attenuation with a positive prescribed upper time taking priority over Delta.
    """

    alpha = expressions[r"\alpha"]
    delta = expressions.get(r"\Delta", S.Zero)
    valid_alpha = And(alpha > 0, alpha < 1)
    upper_time = expressions.get(r"\tau_h", S.Zero)
    prescribed = upper_time > 0
    unbounded_condition = valid_alpha & Eq(delta, 0) & ~prescribed

    if valid_alpha == S.false or (delta.is_negative and prescribed == S.false):

        return S.Zero

    law_alpha = Dummy("attenuation_alpha", real=True)
    law_delta = Dummy("attenuation_delta", real=True)
    # Keep reciprocals outside Piecewise: NumPy eagerly evaluates its branches.
    law_parameters = {
        law_alpha: alpha + Piecewise((S.Zero, valid_alpha), (S.Half - alpha, True)),
        law_delta: delta + Piecewise((S.Zero, delta > 0), (S.One - delta, True)),
    }

    unbounded = unbounded_f_attenuation_computing(
        frequency=expressions[r"\omega"] / (2 * pi),
        alpha=law_alpha,
        frequency_unit=units[r"f"],
        omega_m_inf=expressions[r"\omega_{m-inf}"],
    ).xreplace(law_parameters)

    if unbounded_condition == S.true:

        return unbounded

    tau_0 = units[r"T"] if use_adimensionalization_tau_0 else 1.0
    bounded = bounded_f_attenuation_computing(
        omega=expressions[r"\omega"],
        alpha=law_alpha,
        omega_m_inf=expressions[r"\omega_{m-inf}"],
        tau_m_sup=upper_relaxation_time(
            upper_time=upper_time,
            omega_m_inf=expressions[r"\omega_{m-inf}"],
            period_unit=units[r"T"],
            alpha=law_alpha,
            delta=law_delta,
            q_mu=expressions[r"Q_\mu"],
            tau_0=tau_0,
        ),
        period_unit=units[r"T"],
        tau_0=tau_0,
    ).xreplace(law_parameters)

    return Piecewise(
        (unbounded, unbounded_condition),
        (bounded, valid_alpha & (prescribed | (delta > 0))),
        (S.Zero, True),
    )


def create_rheological_expressions(
    expressions: dict[str, Expr],
    units: dict[str, float],
    component_parameters: ComponentParameters = DEFAULT_COMPONENT_PARAMETERS,
) -> dict[str, Expr]:
    """
    Creates all the needed rheological expressions from their polynomials.
    """

    if (
        component_parameters.viscous_component
        and component_parameters.transient_component
        and r"\eta_k" in expressions
    ):

        raise ValueError("Burgers Kelvin-Voigt parameters cannot be combined with attenuation.")

    expressions[r"\mu_0"] = mu_0_computing(rho_0=expressions[r"\rho_0"], v_s=expressions[r"v_s"])
    expressions[r"\lambda_0"] = lambda_0_computing(
        rho_0=expressions[r"\rho_0"],
        v_p=expressions[r"v_p"],
        mu_0=expressions[r"\mu_0"],
    )

    if component_parameters.prescribed_attenuation is not None:

        if component_parameters.viscous_component or component_parameters.transient_component:

            raise ValueError("Prescribed attenuation excludes other rheology components.")

        real, imaginary = component_parameters.prescribed_attenuation
        expressions[r"\mu"] = expressions[r"\mu_0"] + delta_mu_computing(
            mu_0=expressions[r"\mu_0"],
            q_mu=expressions[r"Q_\mu"],
            f_attenuation=Float(real) + I * Float(imaginary),
        )

    elif component_parameters.transient_component:

        expressions[r"\mu"] = expressions[r"\mu_0"] + delta_mu_computing(
            mu_0=expressions[r"\mu_0"],
            q_mu=expressions[r"Q_\mu"],
            f_attenuation=attenuation_function_computing(
                expressions=expressions,
                units=units,
                use_adimensionalization_tau_0=component_parameters.use_adimensionalization_tau_0,
            ),
        )

    else:

        expressions[r"\mu"] = expressions[r"\mu_0"]

    if not component_parameters.viscous_component:

        m_prime = S.Zero
        b = S.Zero

    else:

        maxwell_characteristic_pulsation = characteristic_pulsation_computing(
            mu=expressions[r"\mu"], eta=expressions[r"\eta_m"]
        )
        m_prime = m_prime_computing(
            maxwell_characteristic_pulsation=maxwell_characteristic_pulsation,
            omega=expressions[r"\omega"],
        )
        b = (
            S.Zero
            if r"\eta_k" not in expressions
            else b_computing(
                maxwell_characteristic_pulsation=maxwell_characteristic_pulsation,
                kelvin_characteristic_pulsation=characteristic_pulsation_computing(
                    mu=mu_k_computing(
                        mu_k1=expressions[r"\mu_{k1}"],
                        c=expressions[r"c"],
                        mu_0=expressions[r"\mu_0"],
                    ),
                    eta=expressions[r"\eta_k"],
                ),
                burgers_characteristic_pulsation=characteristic_pulsation_computing(
                    mu=expressions[r"\mu_0"], eta=expressions[r"\eta_k"]
                ),
                omega=expressions[r"\omega"],
            )
        )

    expressions[r"\mu_{complex}"] = mu_computing(
        mu=expressions[r"\mu"],
        m_prime=m_prime,
        b=b,
    )
    # Hypothesis that compressibility is reduced to its elastic component.
    expressions[r"\lambda_{complex}"] = expressions[r"\lambda_0"] - 2.0 / 3.0 * (
        expressions[r"\mu_{complex}"] - expressions[r"\mu_0"]
    )

    return expressions


def fluid_system_matrix(expressions: dict[str, Expr]) -> MutableDenseMatrix:
    """
    Defines the fluid integration system matrix.
    """

    # Smylie (2013) Eq.9.42 & 9.43.
    c_1_1 = 4.0 * expressions[r"\rho_0"] / expressions[r"g_0"]

    return MutableDenseMatrix(
        [
            [c_1_1, S.One],
            [
                (expressions[r"n"] * (expressions[r"n"] + 1.0) / expressions[r"x"] ** 2)
                - 16.0 * expressions[r"\rho_0"] / (expressions[r"g_0"] * expressions[r"x"]),
                (-2.0 / expressions[r"x"]) - c_1_1,
            ],
        ]
    )


def solid_system_matrix(
    expressions: dict[str, Expr],
    components: ComponentParameters = DEFAULT_COMPONENT_PARAMETERS,
    dynamic_term: bool = True,
) -> MutableDenseMatrix:
    """
    Defines the solid system with independent inertia; components is retained for compatibility.
    """

    del components

    # Intermediate variables for lisibility.
    dyn_term = -expressions[r"\rho_0"] * expressions[r"\omega"] ** 2.0 if dynamic_term else S.Zero
    n_1 = expressions[r"n"] * (expressions[r"n"] + 1.0)
    b = 1.0 / (expressions[r"\lambda_{complex}"] + 2.0 * expressions[r"\mu_{complex}"])
    c = (
        2.0
        * expressions[r"\mu_{complex}"]
        * (3.0 * expressions[r"\lambda_{complex}"] + 2.0 * expressions[r"\mu_{complex}"])
        * b
    )

    return MutableDenseMatrix(
        [
            [
                -2.0 * expressions[r"\lambda_{complex}"] * b / expressions[r"x"],
                b,
                n_1 * expressions[r"\lambda_{complex}"] * b / expressions[r"x"],
                S.Zero,
                S.Zero,
                S.Zero,
            ],
            [
                (-4.0 * expressions[r"g_0"] * expressions[r"\rho_0"] / expressions[r"x"])
                + (2.0 * c / expressions[r"x"] ** 2)
                + dyn_term,
                -4.0 * expressions[r"\mu_{complex}"] * b / expressions[r"x"],
                n_1
                * (
                    expressions[r"\rho_0"] * expressions[r"g_0"] / expressions[r"x"]
                    - c / (expressions[r"x"] ** 2)
                ),
                n_1 / expressions[r"x"],
                S.Zero,
                -expressions[r"\rho_0"],
            ],
            [
                -1.0 / expressions[r"x"],
                S.Zero,
                1.0 / expressions[r"x"],
                1.0 / expressions[r"\mu_{complex}"],
                S.Zero,
                S.Zero,
            ],
            [
                expressions[r"\rho_0"] * expressions[r"g_0"] / expressions[r"x"]
                - c / expressions[r"x"] ** 2,
                -expressions[r"\lambda_{complex}"] * b / expressions[r"x"],
                (
                    4.0
                    * n_1
                    * expressions[r"\mu_{complex}"]
                    * (expressions[r"\lambda_{complex}"] + expressions[r"\mu_{complex}"])
                    * b
                    - 2.0 * expressions[r"\mu_{complex}"]
                )
                / expressions[r"x"] ** 2
                + dyn_term,
                -3.0 / expressions[r"x"],
                -expressions[r"\rho_0"] / expressions[r"x"],
                S.Zero,
            ],
            [4.0 * expressions[r"\rho_0"], S.Zero, S.Zero, S.Zero, S.Zero, S.One],
            [
                S.Zero,
                S.Zero,
                -4.0 * expressions[r"\rho_0"] * n_1 / expressions[r"x"],
                S.Zero,
                n_1 / expressions[r"x"] ** 2,
                -2.0 / expressions[r"x"],
            ],
        ]
    )


def solid_to_fluid(
    y_1: ndarray,
    y_2: ndarray,
    y_3: ndarray,
    rho_0_fluid_inf: Expr | float,
    g_0_fluid_inf: Expr | float,
) -> ndarray:
    """
    Converts three solid basis solutions to one fluid solution.
    """

    rho = rho_0_fluid_inf
    g = g_0_fluid_inf
    k_1_3 = -y_1[3] / y_3[3]
    k_2_3 = -y_2[3] / y_3[3]
    basis_1 = y_1 + k_1_3 * y_3
    basis_2 = y_2 + k_2_3 * y_3
    q_1 = g * basis_1[0] - basis_1[4] - basis_1[1] / rho
    q_2 = g * basis_2[0] - basis_2[4] - basis_2[1] / rho
    k_k = -q_1 / q_2
    solid = basis_1 + k_k * basis_2

    return array(
        [
            solid[4],
            solid[5] + (4.0 / g) * solid[1],
        ],
        dtype=complex,
    )


def fluid_to_solid(
    yf_1: ndarray, rho_0_fluid_sup: Expr | float, g_0_fluid_sup: Expr | float
) -> tuple[ndarray, ndarray, ndarray]:
    """
    Converts the y_i system solution at a fluid/solid interface.
    """

    return (
        array(
            [
                1.0,
                g_0_fluid_sup * rho_0_fluid_sup,
                0.0,
                0.0,
                0.0,
                -4.0 * rho_0_fluid_sup,
            ],
            dtype=complex,
        ),
        array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=complex),
        array([yf_1[0] / g_0_fluid_sup, 0.0, 0.0, 0.0, yf_1[0], yf_1[1]], dtype=complex),
    )


def surface_solution(
    n: int,
    y_1_s: list[Expr],
    y_2_s: list[Expr],
    y_3_s: list[Expr],
    g_0_surface: Expr,
) -> MutableDenseMatrix:
    """
    Returns Love numbers from the y_i system solution at Earth surface.
    To call for the very last layer.
    """

    surface_factor_1 = (2.0 * n + 1.0) * g_0_surface
    surface_factor_2 = surface_factor_1 * g_0_surface / 4.0

    # Forms the outer surface vectors. See Okubo & Saito (1983), Saito (1978).
    d_marix_load = MutableDenseMatrix([[-surface_factor_2, S.Zero, surface_factor_1]])
    d_matrix_shear = MutableDenseMatrix([[S.Zero, surface_factor_2 / (n * (n + 1)), S.Zero]])
    d_matrix_potential = MutableDenseMatrix([[S.Zero, S.Zero, surface_factor_1]])

    # Forms the G matrix from integrated solutions.
    g_matrix_inv = MutableDenseMatrix(
        [
            [y_1_s[1], y_2_s[1], y_3_s[1]],
            [y_1_s[3], y_2_s[3], y_3_s[3]],
            [
                (y_1_s[5] + (n + 1.0) * y_1_s[4]),
                (y_2_s[5] + (n + 1.0) * y_2_s[4]),
                (y_3_s[5] + (n + 1.0) * y_3_s[4]),
            ],
        ]
    ).inv()

    # Love numbers.
    love = []

    # Iterates on boundary conditions.
    for d_matrix in [d_marix_load] + ([] if n == 1 else [d_matrix_shear, d_matrix_potential]):

        # Solves the system.
        m_vector = Matrix(g_matrix_inv @ d_matrix.T)

        # Computes solutions.
        love += [
            DotProduct(MutableDenseMatrix([y_1_s[0], y_2_s[0], y_3_s[0]]), m_vector),
            DotProduct(MutableDenseMatrix([y_1_s[2], y_2_s[2], y_3_s[2]]), m_vector),
            DotProduct(MutableDenseMatrix([y_1_s[4], y_2_s[4], y_3_s[4]]), m_vector) / g_0_surface
            - 1.0,  # Because k + 1 is solution.
        ]

    love = MutableDenseMatrix(love)

    # Transforms to the isomorphic frame (Blewitt, 2003) for which the potential field outside
    # the Earth vanishes (e.g. Merriam 1985).
    if n == 1:

        return MutableDenseMatrix(  # Substracts k_load from h_load and l_load.
            [
                [love[0] - love[2], love[1] - love[2], S.Zero],
                [S.Zero, S.Zero, S.Zero],
                [S.Zero, S.Zero, S.Zero],
            ]
        )

    love[5] += 1.0  # No shear component on the unperturbed potential.

    return love.reshape(rows=3, cols=3)
