"""
Solid Earth model description class for preprocessing.
"""

from dataclasses import dataclass
from typing import Callable, Optional, TypedDict, TypeGuard, overload

from numpy import inf, ndarray
from numpy.typing import ArrayLike
from sympy import Basic, Expr, Matrix, MatrixBase, MutableDenseMatrix, S, Symbol

from symbolic_base_models import evaluate_terminal_parameters

from .constants import Y_I_STATE_FOR_SURFACE, Y_I_STATE_VECTOR_LINE
from .parameters import (
    DEFAULT_COMPONENT_PARAMETERS,
    DEFAULT_SOLID_EARTH_INTEGRATION_PARAMETERS,
    IntegrationParameters,
    SolidEarthModelParameters,
)
from .rheological_formulas import (
    create_rheological_expressions,
    fluid_system_matrix,
    g_0_computing,
    solid_system_matrix,
    surface_solution,
)


class SerializedLayerModel(TypedDict):
    """
    JSON layer with bounds in metres and an infinite polynomial saved as ["inf"].
    """

    r_inf: int | float
    r_sup: int | float
    name: str
    polynomials: dict[str, list[float] | list[int | float | str]]
    parameter_symbols: dict[str, list[str]]


class SerializedLoveNumbers(TypedDict):
    """
    JSON result arrays shared by saved models and cached computation results.
    """

    love_numbers: dict[str, dict[int, list[list[list[int | float]]]]]
    love_number_partials: dict[str, dict[str, dict[int, list[list[list[int | float]]]]]]


class SerializedProfileDescription(TypedDict):
    """
    JSON profile data before replacing infinite polynomial sentinels.
    """

    layer_names: list[str]
    r_limits: list[int | float]
    optional_crust_values: dict[str, int | float | None] | None
    polynomials: dict[str, list[list[int | float | str]]]


def has_numeric_coefficients(
    polynomials: dict[str, list[list[int | float | str]]],
) -> TypeGuard[dict[str, list[list[float]]]]:
    """
    Checks coefficients after profile parsing has validated the surrounding structure.
    """

    return all(
        isinstance(coefficient, (int, float))
        for layers in polynomials.values()
        for polynomial in layers
        for coefficient in polynomial
    )


def validate_numeric_polynomials(
    polynomials: dict[str, list[list[int | float | str]]],
) -> dict[str, list[list[float]]]:
    """
    Validates numeric profile coefficients while preserving the original shared lists.
    """

    if not has_numeric_coefficients(polynomials):

        raise ValueError("Profile coefficients must be numeric after replacing 'inf' sentinels.")

    return polynomials


class LayerModel:
    """
    Describes a layer with bounds normalized by the model's radius unit.
    """

    def __init__(self, r_inf: float = 0.0, r_sup: float = 0.0, name: str = "") -> None:

        self.r_inf = r_inf
        self.r_sup = r_sup
        self.name = name
        self.polynomials: dict[str, list[float]] = {}
        self.parameter_symbols: dict[str, list[Expr]] = {}
        self.propagator: Optional[Callable[..., ArrayLike] | MutableDenseMatrix] = None
        self.partial_propagators: Optional[dict[str, Callable[..., ArrayLike]]] = None

    def update_polynomials(self, polynomials: dict[str, list[list[float]]], i_layer: int) -> None:
        """
        Updates the layer data structure attributes with input numerical values and create the
        expressions accordingly.
        """

        self.polynomials |= {
            parameter: polynomials_per_layer[i_layer]
            for parameter, polynomials_per_layer in polynomials.items()
        }

        self.parameter_symbols |= {
            parameter: [
                Symbol(parameter + "^{" + "_".join((self.name, str(k))) + "}")
                for k in range(len(polynomials_per_layer[i_layer]))
            ]
            for parameter, polynomials_per_layer in polynomials.items()
        }

    def to_serializable(self, radius_unit: float) -> SerializedLayerModel:
        """
        Serializes the layer with dimensional bounds in metres.
        """

        return {
            "r_inf": self.r_inf * radius_unit,
            "r_sup": self.r_sup * radius_unit,
            "name": self.name,
            "polynomials": {
                parameter: ["inf"] if inf in values else values
                for parameter, values in self.polynomials.items()
            },
            "parameter_symbols": {
                parameter: [str(expression) for expression in expressions]
                for parameter, expressions in self.parameter_symbols.items()
            },
        }

    def get_parameters_dict(self) -> tuple[dict[str, float], dict[str, Expr]]:
        """
        Returns the dictionary of parameter values and the dictionary of parameter expressions.
        """

        parameter_values = {}
        parameter_expressions = {}

        for parameter, polynomial in self.polynomials.items():

            parameter_values |= {
                str(self.parameter_symbols[parameter][polynomial_degree]): polynomial_coefficient
                for polynomial_degree, polynomial_coefficient in enumerate(polynomial)
            }
            parameter_expressions |= {
                str(self.parameter_symbols[parameter][polynomial_degree]): self.parameter_symbols[
                    parameter
                ][polynomial_degree]
                for polynomial_degree in range(len(polynomial))
            }

        return parameter_values, parameter_expressions

    def evaluate(self, variable: str = r"\rho_0", r_inf: bool = False) -> float:
        """
        Evaluates a dimensional variable at the normalized lower or upper layer boundary.
        """

        return sum(
            coefficient * (self.r_inf if r_inf else self.r_sup) ** degree
            for degree, coefficient in enumerate(self.polynomials[variable])
        )

    def high_degree_approximation(
        self,
        n: int,
        integration_parameters: IntegrationParameters = DEFAULT_SOLID_EARTH_INTEGRATION_PARAMETERS,
    ) -> bool:
        """
        Checks whether to use high degrees approximation or not.
        """

        return self.r_sup**n < integration_parameters.high_degrees_radius_sensibility


class Expressions:
    """
    All sympy related attributes needed by a solid Earth numerical model.
    """

    def __init__(self) -> None:

        self.expressions: dict[str, Expr | MutableDenseMatrix] = {}
        self.parameter_expressions: dict[str, Expr] = {}
        self.terminal_parameter_values: dict[str, float] = {}

    def scalar_expression(self, name: str) -> Expr:
        """
        Returns a scalar expression from this model's expression registry.
        """

        expression = self.expressions[name]

        if not isinstance(expression, Expr):

            raise TypeError(f"{name} must be a scalar expression.")

        return expression

    def matrix_expression(self, name: str) -> MutableDenseMatrix:
        """
        Returns a matrix expression from this model's expression registry.
        """

        expression = self.expressions[name]

        if not isinstance(expression, MutableDenseMatrix):

            raise TypeError(f"{name} must be a matrix expression.")

        return expression

    @overload
    def evaluate[MatrixT: MatrixBase](
        self, expression: MatrixT, x: Optional[float] = None
    ) -> MatrixT: ...

    @overload
    def evaluate(self, expression: Expr, x: Optional[float] = None) -> Expr | float: ...

    @overload
    def evaluate(
        self, expression: str, x: Optional[float] = None
    ) -> Expr | MutableDenseMatrix | float: ...

    def evaluate(
        self,
        expression: Expr | MatrixBase | str,
        x: Optional[float] = None,
    ) -> Basic | MatrixBase | float:
        """
        Replaces terminal parameters, preserving matrix and native scalar replacement types.
        """

        evaluated_expression = evaluate_terminal_parameters(
            expression=(
                expression if not isinstance(expression, str) else self.expressions[expression]
            ),
            parameter_expressions=self.parameter_expressions,
            terminal_parameter_values=self.terminal_parameter_values,
        )

        if x is None or not isinstance(evaluated_expression, (Expr, MatrixBase)):

            return evaluated_expression

        return evaluated_expression.xreplace(rule={self.scalar_expression(r"x"): x})

    def create_propagators(
        self,
        model: SolidEarthModelParameters,
        layer_models: list[LayerModel],
        units: dict[str, float],
    ) -> None:
        """
        Creates all rheological expressions, for every layer, needed for the y_i system
        integration.
        """

        i_layer_icb, i_layer_cmb = model.structure_parameters.resolved_layer_indices

        self.expressions[r"g_0"] = S.Zero
        self.expressions[r"x"] = Symbol(r"x")
        self.expressions[r"n"] = Symbol(r"n")
        self.expressions[r"\omega"] = Symbol(r"\omega")

        for i_layer, layer_model in enumerate(layer_models):

            x_inf = layer_model.r_inf
            self.expressions.pop(r"\tau_h", None)
            self.expressions |= {
                parameter: sum(
                    (
                        # Makes all parameters unitless.
                        (symbol / (1.0 if parameter not in units else units[parameter]))
                        * self.scalar_expression(r"x") ** degree
                        for degree, symbol in enumerate(polynomial_expression)
                    ),
                    start=S.Zero,
                )
                for parameter, polynomial_expression in layer_model.parameter_symbols.items()
            }
            self.expressions |= create_rheological_expressions(
                expressions={
                    name: expression
                    for name, expression in self.expressions.items()
                    if isinstance(expression, Expr)
                },
                units=units,
                component_parameters=(
                    DEFAULT_COMPONENT_PARAMETERS
                    if i_layer < i_layer_cmb
                    else model.component_parameters
                ),
            )
            self.expressions[r"g_0"] = g_0_computing(
                x=self.scalar_expression(r"x"),
                rho_0=self.scalar_expression(r"\rho_0"),
                g_0_inf=self.scalar_expression(r"g_0"),
                x_inf=x_inf,
            )
            self.expressions[r"g_0^{layer_{" + str(i_layer) + "}}"] = self.expressions[r"g_0"]
            scalar_expressions = {
                name: expression
                for name, expression in self.expressions.items()
                if isinstance(expression, Expr)
            }
            matrix_expression = (
                fluid_system_matrix(expressions=scalar_expressions)
                if i_layer_cmb > i_layer >= i_layer_icb
                else solid_system_matrix(
                    expressions=scalar_expressions,
                    dynamic_term=model.structure_parameters.dynamic_term,
                    components=(
                        DEFAULT_COMPONENT_PARAMETERS
                        if i_layer < i_layer_cmb
                        else model.component_parameters
                    ),
                )
            )
            layer_models[i_layer].propagator = Matrix(
                matrix_expression
                @ Matrix(
                    Y_I_STATE_VECTOR_LINE[: (2 if (i_layer_cmb > i_layer >= i_layer_icb) else 6)]
                )
            )
            terminal_parameter_values, parameter_expressions = layer_models[
                i_layer
            ].get_parameters_dict()
            self.terminal_parameter_values |= terminal_parameter_values
            self.parameter_expressions |= parameter_expressions

    def define_love_number_expressions(self, n: int) -> None:
        """
        (3, 3) Love numbers from (3, 6) y_i surface solutions.
        """

        self.expressions[r"L_n"] = surface_solution(
            n=n,
            y_1_s=Y_I_STATE_FOR_SURFACE[0],
            y_2_s=Y_I_STATE_FOR_SURFACE[1],
            y_3_s=Y_I_STATE_FOR_SURFACE[2],
            g_0_surface=self.scalar_expression(r"g_0"),
        )


@dataclass
class IntegrationContext:
    """
    Describes the local context of an already performed integration. Needed for partial derivatives
    quadrature.
    """

    n: int
    i_omega: int
    omega: float
    x_tabs: list[list[ndarray]]
    y_tabs: list[list[ndarray]]
