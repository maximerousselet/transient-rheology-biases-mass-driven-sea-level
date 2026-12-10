"""
Numerical constants.
"""

from functools import lru_cache
from math import exp as real_exp
from math import inf, log
from pathlib import Path

from matplotlib.figure import Figure
from numpy import arange, array, asarray, concatenate, exp, float64, pi
from numpy.polynomial.laguerre import laggauss
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from sympy import Expr, symbols

from symbolic_base_models import (
    SOLID_EARTH_MODEL_PROFILES,
    output_directory,
    validate_output_directory,
)

DATA_PATH = output_directory("alna")
FIGURES_PATH = output_directory("alna", kind="figures")
SCIENTIFIC_DATA_PATH = output_directory("alna", "scientific_tests")
SCIENTIFIC_NUMERICAL_MODELS_PATH = SCIENTIFIC_DATA_PATH / "solid_earth_numerical_models"

N_GAUSS_LAGUERRE = 64
N_LERCH_SERIES = 50
T_GAUSS_LAGUERRE, W_GAUSS_LAGUERRE = laggauss(deg=N_GAUSS_LAGUERRE)
DEFAULT_UUID_LENGTH = 10
DEFAULT_PARAMETERS_NAME = "parameters"
WORKDIR = Path(__file__).resolve().parents[1]
LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH = WORKDIR.joinpath(
    "solid_earth_model_profile_descriptions"
)
LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH: dict[str, Path] = {
    model_part: LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH.joinpath(model_part)
    for model_part in SOLID_EARTH_MODEL_PROFILES
}
SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH = (
    LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH
)
SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH: dict[str, Path] = {
    model_part: SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH.joinpath(model_part)
    for model_part in SOLID_EARTH_MODEL_PROFILES
}
SOLID_EARTH_NUMERICAL_MODELS_PATH = DATA_PATH.joinpath("solid_earth_numerical_models")
ELASTIC_INTEGRATION_PATH = SCIENTIFIC_NUMERICAL_MODELS_PATH.joinpath("elastic_integration")
# Michel et al. (2021) reference Love numbers for validation.
DEFAULT_REFERENCE_LOVE_NUMBERS_PATH = WORKDIR.parent / "elastic_benchmark"

# For parallel computing.
DEFAULT_PERIOD_TAB_PER_DEGREE_FILE_NAME = "period_tab_per_degree"
DEFAULT_PERIOD_TAB_PER_DEGREE_PATH = DATA_PATH.joinpath("period_tab_per_degree")
DEFAULT_PARAMETER_LINES_FILE_NAME = "parameter_lines.jsonl"
DEFAULT_PARAMETER_LINES_PATH = DATA_PATH.joinpath("parameter_lines")
PARAMETERS_FILE_PATH = WORKDIR
PARAMETERS_SAVE_PATH = DATA_PATH.joinpath("solid_earth_parameters")
PARTIAL_PERIOD_TAB = array(object=[1.0, 9.3, 18.6])  # (yr).
ELASTIC_PERIOD_TAB = array(object=[1.0], dtype=float)  # (yr).


# Universal Gravitationnal constant (m^3.kg^-1.s^-2).
G = 6.67430e-11

# s.y^-1
SECONDS_PER_YEAR = 365.25 * 86400
COMPLEX_PARTS = ["real", "imag"]

# For integration.
INITIAL_Y_I = (
    array(
        object=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        dtype=complex,
    ),
    array(
        object=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        dtype=complex,
    ),
    array(
        object=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        dtype=complex,
    ),
)
Y_I_STATE_VECTOR_LINE = list(symbols(r"y_1 y_2 y_3 y_4 y_5 y_6"))
Y_I_STATE_FOR_SURFACE: list[list[Expr]] = [
    list(
        symbols(
            r" ".join(
                ("y_" + str(i_line + 1) + "_" + str(i_component + 1) for i_component in range(6))
            )
        )
    )
    for i_line in range(3)
]


def lerch_series(z: complex, s: int, a: float, n: int = N_LERCH_SERIES) -> complex:
    """
    Direct series for |z| < 1.
    """

    zn = 1.0 + 0j
    out = 0.0 + 0j

    for k in range(n):

        out += zn / ((k + a) ** s)
        zn *= z

    return out + zn / (1 - z) / ((n + a) ** s)


def lerch_integral(
    z: complex,
    s: int,
    a: float,
    t: NDArray[float64] = T_GAUSS_LAGUERRE,
    w: NDArray[float64] = W_GAUSS_LAGUERRE,
) -> complex:
    """
    Uses adaptive integration by default; nondefault node/weight arrays request a fixed rule.
    """

    if t is T_GAUSS_LAGUERRE and w is W_GAUSS_LAGUERRE:

        return adaptive_lerch_integral(z=z, s=s, a=a)

    denom = 1.0 - z * exp(-t)

    if s == 1:

        f = exp(-(a - 1) * t) / denom

    elif s == 2:

        f = t * exp(-(a - 1) * t) / denom

    else:

        raise ValueError("Lerch integration requires order 1 or 2.")

    return sum(w * f)


def adaptive_lerch_integral(z: complex, s: int, a: float) -> complex:
    """
    Resolves the small-a tail using u=a*t and adaptive integration off the real branch cut.
    """

    if a <= 0 or s not in (1, 2):

        raise ValueError("Adaptive Lerch integration requires a > 0 and order 1 or 2.")

    if z.imag == 0 and z.real >= 1:

        raise ValueError("Adaptive Lerch integration excludes the real branch cut [1, infinity).")

    # Compiled expressions may supply NumPy scalars; quadrature uses Python scalar arithmetic.
    z = complex(z)
    a = float(a)
    log_argument = log(abs(z)) if z else 0.0
    transition = a * log_argument
    scale = real_exp(-min(a, 1.0) * max(log_argument, 0.0))
    points = sorted(
        {
            0.0,
            max(0.0, transition - 8 * a),
            max(0.0, transition),
            max(0.0, transition + 8 * a),
            inf,
        }
    )

    def kernel(u: float) -> complex:
        """
        Normalizes the integral amplitude to retain relative accuracy for large arguments.
        """

        return (u if s == 2 else 1.0) * real_exp(-u) / (1.0 - z * real_exp(-u / a)) / scale

    result = 0.0j

    for lower, upper in zip(points[:-1], points[1:]):

        real = quad(lambda u: kernel(u).real, lower, upper, epsabs=1.0e-12, epsrel=1.0e-12)[0]
        imag = quad(lambda u: kernel(u).imag, lower, upper, epsabs=1.0e-12, epsrel=1.0e-12)[0]
        result += complex(real, imag)

    return result * scale / a**s


@lru_cache(maxsize=4096)
def lerch(z: complex, s: int, a: float, n: int = N_LERCH_SERIES) -> complex:
    """
    Evaluates scalar Lerch values, caching repeated layer/frequency arguments in bounded memory.
    """

    if s == 0:

        return 1.0 / (1.0 - z)

    if abs(z) < 0.8:

        return lerch_series(z=z, s=s, a=a, n=n)

    return lerch_integral(z=z, s=s, a=a)


SYMPY_COMPILATION_MODULES_TRANSIENT_FRIENDLY = [
    {"lerchphi": lerch},
    "numpy",
]

# Other low level parameters.
LAYER_DECIMALS = 5
LAYER_NAMES_SEPARATOR = "__"
SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR = 5 * "_"
SOLID_EARTH_NUMERICAL_MODEL_NAME_FROM_INVERTIBLE_PARAMETERS_SEPARATOR = 2 * "-"
LAYERS_SEPARATOR = "___"
VALUES_SEPARATOR = "__"
UNUSED_MODEL_PART_DEFAULT_NAME = "unused"


def renard_number_system(n_max: int) -> list[int]:
    """
    Produces the list [1, 2, 5, 10, 20, ... until n_max.
    """

    result = []
    base = 1

    while base <= n_max:

        for factor in (1, 2, 5):

            value = base * factor

            if value > n_max:

                return result

            result += [value]

        base *= 10

    return result


def generate_degree_tab(n_max: int = 100, n_start_steps: int = 20) -> list[int]:
    """
    Generates the list of degrees for which to compute Love numbers. Applies a Renard number system
    progression.
    """

    initial_list = renard_number_system(n_max=n_max)
    index_start_steps = [
        index for index, value in enumerate(initial_list) if value <= n_start_steps
    ][-1]
    degree_steps = initial_list[:-index_start_steps]
    degree_thresholds = [1] + initial_list[index_start_steps:]

    return concatenate(
        [
            arange(degree_thresholds[i], degree_thresholds[i + 1], degree_step, dtype=int)
            for i, degree_step in enumerate(degree_steps)
        ],
    ).tolist()


def compute_omega_tab(period_tab: ArrayLike) -> NDArray[float64]:
    """
    Pulsation (rad.s^-1) from period (yr).
    """

    return 2 * pi / (SECONDS_PER_YEAR * asarray(a=period_tab, dtype=float))


def save_figure(figure: Figure, figure_title: str, path: Path = FIGURES_PATH) -> None:
    """
    Saves figure to specified path.
    """

    validate_output_directory(path, "alna", "figures")
    path.mkdir(exist_ok=True, parents=True)

    for file_format in ["pdf", "png"]:

        figure.savefig(fname=path.joinpath(figure_title + "." + file_format), format=file_format)
        figure.savefig(fname=path.joinpath(figure_title + "." + file_format), format=file_format)
