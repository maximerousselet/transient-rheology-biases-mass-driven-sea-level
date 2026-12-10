"""
Solid Earth model description class for preprocessing and Solid Earth model class for processing.
"""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from numpy import array, complex128, empty, inf, ndarray, pi, zeros
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from sympy import Expr, MutableDenseMatrix, flatten

from symbolic_base_models import (
    SolidEarthModelPart,
    adaptive_runge_kutta_45,
    load_base_model,
    non_adaptive_runge_kutta_45,
    partial_symbols,
    save_base_model,
    validate_output_directory,
    vector_variation_equation,
)

from .constants import (
    COMPLEX_PARTS,
    INITIAL_Y_I,
    LAYER_DECIMALS,
    LAYERS_SEPARATOR,
    LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH,
    SOLID_EARTH_NUMERICAL_MODEL_NAME_FROM_INVERTIBLE_PARAMETERS_SEPARATOR,
    SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR,
    SOLID_EARTH_NUMERICAL_MODELS_PATH,
    Y_I_STATE_FOR_SURFACE,
    Y_I_STATE_VECTOR_LINE,
    G,
    compute_omega_tab,
)
from .model_serialization import model_payload
from .parameters import (
    SolidEarthParameters,
    compose_name_with_invertible_parameters,
    format_name_function,
)
from .rheological_formulas import fluid_to_solid, solid_to_fluid
from .sub_models import (
    Expressions,
    IntegrationContext,
    LayerModel,
    SerializedLoveNumbers,
    SerializedProfileDescription,
    validate_numeric_polynomials,
)
from .symbolic_compilation import lambdify_cse


class SolidEarthNumericalModel(BaseModel):
    """
    Describes a solid Earth model numerically. Manages the pre-processing when instanciating and
    merging. Layer bounds are normalized by the model's radius unit.
    """

    name: str
    layer_models: list[LayerModel]
    solid_earth_parameters: SolidEarthParameters
    units: dict[str, float] = {}
    love_numbers: dict[str, dict[int, ndarray]] = {}
    love_number_partials: dict[str, dict[str, dict[int, ndarray]]] = {}
    expressions: Expressions = Field(default_factory=Expressions)  # Unsaved symbolic attributes.

    model_config = ConfigDict(arbitrary_types_allowed=True)  # To authorize arrays.

    def save(self, path: Path = SOLID_EARTH_NUMERICAL_MODELS_PATH) -> None:
        """
        Serialize the numerical model and saves in a (.JSON) file.
        """

        validate_output_directory(path, "alna")
        save_base_model(
            obj=model_payload(self),
            name=self.name,
            path=path,
        )

    def merge(
        self,
        solid_earth_model_description: "SolidEarthModelDescription",
        name: str,
    ) -> None:
        """
        Merges with another component
        """

        self.name = SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR.join((self.name, name))
        _, i_layer_main = (
            self.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
        )
        r_limits = solid_earth_model_description.normalized_r_limits(
            radius_unit=self.solid_earth_parameters.model.resolved_radius_unit
        )
        r_inf = self.layer_models[i_layer_main].r_inf
        i_layer_merging_component = 0
        new_layer_models = self.layer_models[:i_layer_main]
        merging_component_layer_models = [
            LayerModel(r_inf=r_inf, r_sup=r_sup, name=layer_name)
            for r_inf, r_sup, layer_name in zip(
                r_limits[:-1],
                r_limits[1:],
                solid_earth_model_description.layer_names,
            )
        ]

        polynomials = solid_earth_model_description.numeric_polynomials

        for i_layer, layer_model in enumerate(merging_component_layer_models):

            layer_model.update_polynomials(polynomials=polynomials, i_layer=i_layer)

        while r_inf < self.layer_models[-1].r_sup:

            memorized_r_inf = r_inf
            layer_name = LAYERS_SEPARATOR.join(
                (
                    self.layer_models[i_layer_main].name,
                    solid_earth_model_description.layer_names[i_layer_merging_component],
                )
            )
            polynomials = (
                self.layer_models[i_layer_main].polynomials
                | merging_component_layer_models[i_layer_merging_component].polynomials
            )
            parameter_symbols = (
                self.layer_models[i_layer_main].parameter_symbols
                | merging_component_layer_models[i_layer_merging_component].parameter_symbols
            )

            if r_limits[i_layer_merging_component + 1] < self.layer_models[i_layer_main].r_sup:

                i_layer_merging_component += 1
                r_inf = r_limits[i_layer_merging_component]

            else:

                r_inf = self.layer_models[i_layer_main].r_sup
                i_layer_main += 1

            if r_inf != memorized_r_inf:

                new_layer_models += [
                    LayerModel(r_inf=memorized_r_inf, r_sup=r_inf, name=layer_name)
                ]
                new_layer_models[-1].polynomials = polynomials
                new_layer_models[-1].parameter_symbols = parameter_symbols

        self.layer_models = new_layer_models

    def merge_all(self, models: dict[str, str]) -> None:
        """
        Merges the elastic component with the other components: attenuation, transient and viscous.
        """

        for component in SolidEarthModelPart:

            if component == SolidEarthModelPart.ELASTIC:

                continue

            self.merge(
                solid_earth_model_description=SolidEarthModelDescription(
                    name=models[component.value],
                    solid_earth_model_part=component,
                ),
                name=models[component.value],
            )

    def create_propagators(self) -> None:
        """
        Creates the scaled symbols and propagators for the Y_i system.
        """

        model_parameters = self.solid_earth_parameters.model
        _, i_layer_cmb = model_parameters.structure_parameters.resolved_layer_indices
        self.units = {
            r"R": model_parameters.resolved_radius_unit,
            r"\rho_0": self.layer_models[i_layer_cmb].evaluate(
                r_inf=True,
            ),
        }
        self.units[r"T"] = (self.units[r"\rho_0"] * pi * G) ** (-0.5)
        self.units[r"\eta_m"] = self.units[r"\rho_0"] * self.units[r"R"] ** 2 / self.units[r"T"]
        self.units[r"v_p"] = self.units[r"R"] / self.units[r"T"]
        self.units[r"g_0"] = self.units[r"R"] / self.units[r"T"] ** 2
        self.units[r"\mu_0"] = self.units[r"\rho_0"] * self.units[r"R"] ** 2 / self.units[r"T"] ** 2
        self.units[r"v_s"] = self.units[r"v_p"]
        self.units[r"\lambda_0"] = self.units[r"\mu_0"]
        self.units[r"f"] = 1.0 / self.units[r"T"]
        self.units[r"\omega_{m-inf}"] = self.units[r"f"]
        self.units[r"\tau_h"] = self.units[r"T"]
        self.units[r"\mu_{k1}"] = self.units[r"\mu_0"]
        self.units[r"\eta_k"] = self.units[r"\eta_m"]
        self.expressions.create_propagators(
            model=self.solid_earth_parameters.model,
            layer_models=self.layer_models,
            units=self.units,
        )

    def initialize_love_numbers_computing(
        self,
        period_tab_per_degree: dict[int, ndarray],
        parameters_to_invert: list[str],
    ) -> tuple[dict[str, list[Expr]], dict[str, MutableDenseMatrix]]:
        """
        Symbolic preprocessing providing compiled functions for numerical integration.
        """

        # Creates the y_i abstract system and updates all symbols and numerical values.
        self.create_propagators()
        partial_expressions_per_parameter: dict[str, list[Expr]] = {
            parameter: [] for parameter in parameters_to_invert
        }
        partials_matrix_per_parameter = {}

        # Defines formally the partial derivative symbols.
        if self.solid_earth_parameters.compute_partials:

            for parameter in parameters_to_invert:

                partial_expressions, partials_matrix_for_parameter = partial_symbols(
                    parameter=self.expressions.parameter_expressions[parameter],
                    state_vector_line=Y_I_STATE_VECTOR_LINE,
                )
                partial_expressions_per_parameter[parameter] = partial_expressions
                partials_matrix_per_parameter[parameter] = partials_matrix_for_parameter

        self.love_numbers = {
            part: {
                int(n): zeros(shape=(len(period_tab), 3, 3), dtype=float)
                for n, period_tab in period_tab_per_degree.items()
            }
            for part in COMPLEX_PARTS
        }
        self.love_number_partials = {
            part: {
                parameter: {
                    int(n): zeros(shape=(len(period_tab), 3, 3), dtype=float)
                    for n, period_tab in period_tab_per_degree.items()
                }
                for parameter in parameters_to_invert
            }
            for part in COMPLEX_PARTS
        }

        return partial_expressions_per_parameter, partials_matrix_per_parameter

    def integrate_y_i_layer(
        self,
        i_layer: int,
        y_i: ndarray,
        arguments: tuple[int, float],
        propagator: Callable[..., ArrayLike],
    ) -> tuple[ndarray, ndarray]:
        """
        Integrates the y_i system through a layer and returns normalized radii.
        """

        radius_unit = self.solid_earth_parameters.model.resolved_radius_unit

        if self.layer_models[i_layer].high_degree_approximation(
            n=arguments[0],
            integration_parameters=self.solid_earth_parameters.integration_parameters,
        ):

            return array(object=[self.layer_models[i_layer].r_inf]), array(object=[y_i])

        x_inf = max(
            self.layer_models[i_layer].r_inf,
            self.solid_earth_parameters.integration_parameters.minimal_radius / radius_unit,
        )
        x_sup = self.layer_models[i_layer].r_sup
        x, y = adaptive_runge_kutta_45(
            fun=propagator,
            t_bounds=(
                x_inf,
                x_sup,
                (x_sup - x_inf)
                / self.solid_earth_parameters.integration_parameters.minimal_layer_radius_factor,
            ),
            y_0=y_i,
            tolerances=(
                self.solid_earth_parameters.integration_parameters.atol,
                self.solid_earth_parameters.integration_parameters.rtol,
            ),
            arguments=arguments,
        )

        return x, y

    def integrate_y_i_system(
        self, arguments: tuple[int, float]
    ) -> tuple[list[list[ndarray]], list[list[ndarray]]]:
        """
        Performs the y_i system integration.
        """

        y_1, y_2, y_3 = INITIAL_Y_I
        layer_indices = (
            self.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
        )
        y_fluid: ndarray | None = None
        y_init: tuple[ndarray, ...] | None = None

        # Per layer and per boundary condition.
        x_tabs: list[list[ndarray]] = []
        y_tabs: list[list[ndarray]] = []

        for i_layer, layer_model in enumerate(self.layer_models):

            if not callable(layer_model.propagator):

                raise ValueError("Compile the layer propagators before integration.")

            # Inner core layers.
            if i_layer < layer_indices[0]:

                # The whole x-dependent solution is not needed for the core.
                y_1 = self.integrate_y_i_layer(
                    i_layer=i_layer, y_i=y_1, arguments=arguments, propagator=layer_model.propagator
                )[1][-1]
                y_2 = self.integrate_y_i_layer(
                    i_layer=i_layer, y_i=y_2, arguments=arguments, propagator=layer_model.propagator
                )[1][-1]
                y_3 = self.integrate_y_i_layer(
                    i_layer=i_layer, y_i=y_3, arguments=arguments, propagator=layer_model.propagator
                )[1][-1]

            # Fluid core layers.
            elif i_layer < layer_indices[1]:

                if i_layer == layer_indices[0]:

                    # Meaning integration has been skipped in the Inner core for high degrees.
                    if y_3[3] == 0.0:

                        y_fluid = array(object=[0.0, 1.0], dtype=complex)

                    else:

                        y_fluid = solid_to_fluid(
                            y_1=y_1,
                            y_2=y_2,
                            y_3=y_3,
                            rho_0_fluid_inf=layer_model.evaluate(
                                r_inf=True,
                            )
                            / self.units[r"\rho_0"],
                            g_0_fluid_inf=self.expressions.evaluate(
                                expression=self.expressions.scalar_expression(
                                    r"g_0^{layer_{" + str(i_layer) + "}}"
                                ),
                                x=layer_model.r_inf,
                            ),
                        )

                assert y_fluid is not None

                # The whole x-dependent solution is not needed for the core.
                y_fluid = self.integrate_y_i_layer(
                    i_layer=i_layer,
                    y_i=y_fluid,
                    arguments=arguments,
                    propagator=layer_model.propagator,
                )[1][-1]

                assert y_fluid is not None

                if i_layer == layer_indices[1] - 1:

                    y_init = fluid_to_solid(
                        yf_1=y_fluid,
                        rho_0_fluid_sup=layer_model.evaluate() / self.units[r"\rho_0"],
                        g_0_fluid_sup=self.expressions.evaluate(
                            expression=self.expressions.scalar_expression(
                                r"g_0^{layer_{" + str(i_layer) + "}}"
                            ),
                            x=layer_model.r_sup,
                        ),
                    )

            # Mantle and crust layers.
            else:

                assert y_init is not None

                x_tabs += [[empty(shape=()), empty(shape=()), empty(shape=())]]
                y_tabs += [[empty(shape=()), empty(shape=()), empty(shape=())]]

                for i, y_i in enumerate(y_init):

                    x_tabs[-1][i], y_tabs[-1][i] = self.integrate_y_i_layer(
                        i_layer=i_layer,
                        y_i=y_i,
                        arguments=arguments,
                        propagator=layer_model.propagator,
                    )

                y_init = tuple(y_i_tab[-1] for y_i_tab in y_tabs[-1])

        return x_tabs, y_tabs

    def compute_love_numbers_from_surface_solution(
        self, integration_context: IntegrationContext
    ) -> None:
        """
        Applies the Love number expressions to the integrated y_i at surface.
        """

        love_number_expression = self.expressions.matrix_expression(r"L_n")

        for y_i_symbols, y_i_tab in zip(Y_I_STATE_FOR_SURFACE, integration_context.y_tabs[-1]):

            # Applies the expression of the solution to the (3, 6) y_i.
            love_number_expression = love_number_expression.xreplace(
                rule=dict(zip(y_i_symbols, y_i_tab[-1]))
            )

        self.expressions.expressions[r"L_n^{\omega}"] = love_number_expression
        love_numbers: NDArray[complex128] = array(
            object=love_number_expression.doit(), dtype=complex
        )
        self.love_numbers["real"][integration_context.n][integration_context.i_omega, :, :] = array(
            object=love_numbers.real, dtype=float
        )

        if array(object=abs(love_numbers.imag)).any():

            self.love_numbers["imag"][integration_context.n][integration_context.i_omega, :, :] = (
                array(object=love_numbers.imag, dtype=float)
            )

    def compute_love_number_partials(
        self,
        integration_context: IntegrationContext,
        parameter: str,
        y_i_all_partial_symbols: dict[str, list[list[Expr]]],
        y_i_partials: ndarray,
    ) -> None:
        """
        Deduces the Love number partial derivates from the y_i partial derivative surface solutions.
        """

        love_number_partials = self.expressions.matrix_expression(
            r"\frac{\partial L_n}{\partial " + parameter + "}"
        )

        for y_i_symbols, y_tab_last_layer, y_i_partial_symbols, y_i_partial in zip(
            Y_I_STATE_FOR_SURFACE,
            integration_context.y_tabs[-1],
            y_i_all_partial_symbols[parameter],
            y_i_partials,
        ):

            love_number_partials = love_number_partials.xreplace(
                rule=dict(zip(y_i_symbols, y_tab_last_layer[-1]))
                | dict(zip(y_i_partial_symbols, y_i_partial))
            )

        love_number_partials_array: NDArray[complex128] = array(
            object=love_number_partials,
            dtype=complex,
        )
        self.love_number_partials["real"][parameter][integration_context.n][
            integration_context.i_omega, :, :
        ] = array(object=love_number_partials_array.real, dtype=float)

        if array(object=love_number_partials_array.imag).any():

            self.love_number_partials["imag"][parameter][integration_context.n][
                integration_context.i_omega, :, :
            ] = array(object=love_number_partials_array.imag, dtype=float)

    def integrate_partials(
        self,
        integration_context: IntegrationContext,
        parameter: str,
        y_i_all_partial_symbols: dict[str, list[list[Expr]]],
    ) -> None:
        """
        Integrates mantle sensitivities with fixed CMB data, interfaces, and reference scales.
        Core and density derivatives are generally incomplete; see EQUATIONS.md.
        """

        y_i_partials = zeros(shape=(3, 6), dtype=complex)
        _, i_layer_cmb = (
            self.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
        )

        # So layer_model actually represents the (i_layer + i_layer_cmb)-th layer.
        for i_layer, layer_model in enumerate(self.layer_models[i_layer_cmb:]):

            if layer_model.partial_propagators is None:

                raise ValueError("Compile the partial propagators before integration.")

            for i_boundary_condition, (x_tab, y_tab) in enumerate(
                zip(integration_context.x_tabs[i_layer], integration_context.y_tabs[i_layer])
            ):

                y_i_partials[i_boundary_condition] = non_adaptive_runge_kutta_45(
                    fun=layer_model.partial_propagators[parameter],
                    t=x_tab,
                    dy_dgamma_0=y_i_partials[i_boundary_condition],
                    y=y_tab,
                    arguments=(integration_context.n, integration_context.omega / self.units[r"f"]),
                )[
                    -1
                ]  # The x-dependent partial is useless.

        self.compute_love_number_partials(
            integration_context=integration_context,
            parameter=parameter,
            y_i_all_partial_symbols=y_i_all_partial_symbols,
            y_i_partials=y_i_partials,
        )

    def compute_love_numbers_for_degree(
        self,
        n: int,
        period_tab: ndarray,
        parameters_to_invert: Collection[str],
    ) -> None:
        """
        Performs the y_i system integration for a single degree n.
        The analytical derivation of Love numbers from y_i system surface solutions being dependent
        on the degree n, the expressions and their partials are defined inside the method and not in
        the preprocessing step.
        """

        # Generates the Love number expression from y_i at x = 1. Depends numerically on n.
        self.expressions.define_love_number_expressions(n=n)
        love_number_expression = self.expressions.matrix_expression(r"L_n")
        y_i_all_partial_symbols: dict[str, list[list[Expr]]] = {}

        if self.solid_earth_parameters.compute_partials:

            for parameter in parameters_to_invert:

                y_i_all_partial_symbols[parameter] = []
                self.expressions.expressions[r"\frac{\partial L_n}{\partial " + parameter + "}"] = (
                    love_number_expression.diff(self.expressions.parameter_expressions[parameter])
                )

                for y_i_state_line_for_surface in Y_I_STATE_FOR_SURFACE:

                    y_i_all_partial_symbols[parameter] += [
                        partial_symbols(
                            parameter=self.expressions.parameter_expressions[parameter],
                            state_vector_line=y_i_state_line_for_surface,
                        )[0]
                    ]

                    for y_i, y_i_partial in zip(
                        y_i_state_line_for_surface, y_i_all_partial_symbols[parameter][-1]
                    ):

                        self.expressions.expressions[
                            r"\frac{\partial L_n}{\partial " + parameter + "}"
                        ] = self.expressions.matrix_expression(
                            r"\frac{\partial L_n}{\partial " + parameter + "}"
                        ) + y_i_partial * love_number_expression.diff(
                            y_i
                        )

                self.expressions.expressions[r"\frac{\partial L_n}{\partial " + parameter + "}"] = (
                    self.expressions.evaluate(
                        expression=self.expressions.matrix_expression(
                            r"\frac{\partial L_n}{\partial " + parameter + "}"
                        ).doit(),
                        x=1,
                    )
                )

        # Apply numerical values so that only the (3, 6) y_i remain.
        self.expressions.expressions[r"L_n"] = self.expressions.evaluate(
            expression=love_number_expression,
            x=1,
        )

        for i_omega, omega in enumerate(compute_omega_tab(period_tab=period_tab)):

            # Integrates the raw y_i system (no partials) through every layer for the 3 boundary
            # conditions.
            x_tabs, y_tabs = self.integrate_y_i_system(arguments=(n, omega / self.units[r"f"]))
            integration_context = IntegrationContext(
                n=n, i_omega=i_omega, omega=omega, x_tabs=x_tabs, y_tabs=y_tabs
            )
            self.compute_love_numbers_from_surface_solution(integration_context=integration_context)

            if self.solid_earth_parameters.compute_partials:

                for parameter in parameters_to_invert:

                    self.integrate_partials(
                        integration_context=integration_context,
                        parameter=parameter,
                        y_i_all_partial_symbols=y_i_all_partial_symbols,
                    )

    def prepare_all_propagators(
        self,
        partial_expressions_per_parameter: dict[str, list[Expr]],
        invertible_parameters_tab: list[float],
        general_propagators_per_layer: list[MutableDenseMatrix],
        general_partial_propagators_per_layer: list[dict[str, MutableDenseMatrix]],
    ) -> None:
        """
        Applies the parameter numerical values to all layer propagators and partial propagators.
        """

        self.name = compose_name_with_invertible_parameters(
            name=self.name.split(
                sep=SOLID_EARTH_NUMERICAL_MODEL_NAME_FROM_INVERTIBLE_PARAMETERS_SEPARATOR
            )[0],
            parameters_to_invert=list(partial_expressions_per_parameter),
            invertible_parameters_tab=invertible_parameters_tab,
        )

        for parameter, value in zip(
            partial_expressions_per_parameter.keys(), invertible_parameters_tab
        ):

            self.expressions.terminal_parameter_values[parameter] = value

        # Replaces all variables by their numerical values in the expressions. Only remain x,
        # omega, n, the 6 y_i and their partial derivatives.
        i_layer_icb, i_layer_cmb = (
            self.solid_earth_parameters.model.structure_parameters.resolved_layer_indices
        )

        for i_layer, layer_model in enumerate(self.layer_models):

            layer_model.partial_propagators = {}

            for parameter in general_partial_propagators_per_layer[i_layer]:

                layer_model.partial_propagators[parameter] = lambdify_cse(
                    args=[
                        self.expressions.scalar_expression(r"x"),
                        Y_I_STATE_VECTOR_LINE,
                        partial_expressions_per_parameter[parameter],
                        self.expressions.scalar_expression(r"n"),
                        self.expressions.scalar_expression(r"\omega"),
                    ],
                    expr=flatten(
                        self.expressions.evaluate(
                            expression=general_partial_propagators_per_layer[i_layer][parameter]
                        ).evalf()
                    ),
                )

            layer_model.propagator = lambdify_cse(
                args=[
                    self.expressions.scalar_expression(r"x"),
                    Y_I_STATE_VECTOR_LINE[
                        : (2 if (i_layer_cmb >= i_layer + 1 > i_layer_icb) else 6)
                    ],
                    self.expressions.scalar_expression(r"n"),
                    self.expressions.scalar_expression(r"\omega"),
                ],
                expr=flatten(
                    self.expressions.evaluate(
                        expression=general_propagators_per_layer[i_layer]
                    ).evalf()
                ),
            )

    def compute_love_numbers(
        self,
        period_tab_per_degree: dict[int, ndarray],  # (yr).
        parameters_to_invert: Optional[dict[str, float]] = None,
        path: Path = SOLID_EARTH_NUMERICAL_MODELS_PATH,
        format_name: bool = True,
        save_result: bool = True,
    ) -> None:
        """
        Performs the y_i system integration for every degree and period of the list.
        """

        if not parameters_to_invert:

            parameters_to_invert = {}

        if format_name:

            self.name = format_name_function(
                name=self.name,
                component_parameters=self.solid_earth_parameters.model.component_parameters,
            )

        partial_expressions_per_parameter, partials_matrix_per_parameter = (
            self.initialize_love_numbers_computing(
                period_tab_per_degree=period_tab_per_degree,
                parameters_to_invert=list(parameters_to_invert.keys()),
            )
        )
        general_propagators_per_layer: list[MutableDenseMatrix] = []
        general_partial_propagators_per_layer: list[dict[str, MutableDenseMatrix]] = []

        # Applies the variation equations on the y_i system for every invertible parameter.
        for layer_model in self.layer_models:

            if not isinstance(layer_model.propagator, MutableDenseMatrix):

                raise ValueError("Create symbolic layer propagators before computing Love numbers.")

            general_propagators_per_layer += [layer_model.propagator]
            general_partial_propagators_per_layer += [{}]

            if self.solid_earth_parameters.compute_partials:

                for parameter in parameters_to_invert.keys():

                    general_partial_propagators_per_layer[-1][parameter] = (
                        vector_variation_equation(
                            dynamic=layer_model.propagator,
                            parameter=self.expressions.parameter_expressions[parameter],
                            partials=partials_matrix_per_parameter[parameter],
                            state_vector_line=Y_I_STATE_VECTOR_LINE,
                        )
                    )

        parallel_context = ParallelContext(
            partial_expressions_per_parameter=partial_expressions_per_parameter,
            propagators_per_layer=general_propagators_per_layer,
            partial_propagators_per_layer=general_partial_propagators_per_layer,
            path=path,
            period_tab_per_degree=period_tab_per_degree,
            save_result=save_result,
        )
        model = compute_love_numbers_job(
            model=self,
            invertible_parameters_tab=list(parameters_to_invert.values()),
            parallel_context=parallel_context,
        )
        self.love_numbers = model.love_numbers
        self.love_number_partials = model.love_number_partials


@dataclass
class ParallelContext:
    """
    Needed arguments for a parallel process to compute Love numbers for a given rheology and a given
    set of invertible parameters.
    """

    partial_expressions_per_parameter: dict[str, list[Expr]]
    propagators_per_layer: list[MutableDenseMatrix]
    partial_propagators_per_layer: list[dict[str, MutableDenseMatrix]]
    path: Path
    period_tab_per_degree: dict[int, ndarray]
    save_result: bool = True


def compute_love_numbers_job(
    model: SolidEarthNumericalModel,
    invertible_parameters_tab: list[float],
    parallel_context: ParallelContext,
) -> SolidEarthNumericalModel:
    """
    Performs the Love number computation for all degrees and periods for a given rheology in
    a process.
    """

    model.prepare_all_propagators(
        partial_expressions_per_parameter=parallel_context.partial_expressions_per_parameter,
        invertible_parameters_tab=invertible_parameters_tab,
        general_propagators_per_layer=parallel_context.propagators_per_layer,
        general_partial_propagators_per_layer=parallel_context.partial_propagators_per_layer,
    )

    if (
        parallel_context.save_result
        and parallel_context.path.joinpath(model.name + ".json").exists()
    ):

        saved = TypeAdapter(SerializedLoveNumbers).validate_python(
            load_base_model(name=model.name, path=parallel_context.path)
        )
        model.love_numbers = {
            part: {degree: array(values) for degree, values in degrees.items()}
            for part, degrees in saved["love_numbers"].items()
        }
        model.love_number_partials = {
            part: {
                parameter: {degree: array(values) for degree, values in degrees.items()}
                for parameter, degrees in parameters.items()
            }
            for part, parameters in saved["love_number_partials"].items()
        }

        return model

    for n, period_tab in parallel_context.period_tab_per_degree.items():

        model.compute_love_numbers_for_degree(
            n=int(n),
            period_tab=array(object=period_tab, dtype=float),
            parameters_to_invert=parallel_context.partial_expressions_per_parameter.keys(),
        )

    if parallel_context.save_result:

        model.save(path=parallel_context.path)

    for i_layer, _ in enumerate(model.layer_models):

        model.layer_models[i_layer].partial_propagators = None
        model.layer_models[i_layer].propagator = None

    return model


class SolidEarthModelDescription:
    """
    Describes physical quantities by polynomials depending on the unitless radius.
    Can be used to encode all different parts of a planetary rheology.
    """

    # Names of the spherical layers.
    layer_names: list[str]
    # Boundaries of the spherical layers in metres, as stored in profile JSON.
    r_limits: list[int | float]
    # Optionally changes the crust values by a constant. Usefull for continental/oceanic crust.
    optional_crust_values: dict[str, int | float | None] | None

    # Polynomials in unitless radius x, keyed by physical quantity:
    # Elastic: v_s and v_p, S/P wave velocities (m.s^-1); \rho_0, density (kg.m^-3).
    # Attenuation: Q_\mu, shear-modulus attenuation coefficient (unitless).
    # Legacy \omega_{m-inf}: f_l (Hz) for unbounded; s_l=1/tau_l (s^-1) for bounded laws.
    # Positive \tau_h (seconds) overrides Delta; zero/omission retains Delta selection.
    # \Delta > 0 defines the relaxed modulus ratio only without a prescribed upper time.
    # Viscous: \eta_m, Maxwell viscosity (Pa.s); optional \eta_k, Kelvin viscosity (Pa.s),
    # \mu_{k1}, Kelvin elasticity constant (Pa), and c (unitless), with mu_K = c * mu_E + mu_{k1}.
    polynomials: dict[str, list[list[int | float | str]]]

    def __init__(
        self,
        name: str,
        solid_earth_model_part: Optional[SolidEarthModelPart] = None,
        path: Optional[Path] = None,
    ) -> None:
        """
        Loads the model file while managing infinite values.
        """

        if path is None:

            if solid_earth_model_part is None:

                raise NotImplementedError

            path = LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH[solid_earth_model_part.value]

        loaded_content = TypeAdapter(SerializedProfileDescription).validate_python(
            load_base_model(name=name, path=path)
        )
        self.layer_names = loaded_content["layer_names"]
        self.r_limits = loaded_content["r_limits"]
        self.optional_crust_values = loaded_content["optional_crust_values"]
        self.polynomials = loaded_content["polynomials"]
        self.manage_infinite_cases()

    @property
    def numeric_polynomials(self) -> dict[str, list[list[float]]]:
        """
        Returns numeric coefficients after validating the profile's infinite-value conversion.
        """

        return validate_numeric_polynomials(self.polynomials)

    def normalized_r_limits(self, radius_unit: float) -> list[float]:
        """
        Normalizes profile bounds after applying the dimensional rounding convention.
        """

        return [
            round(number=radius, ndigits=LAYER_DECIMALS) / radius_unit for radius in self.r_limits
        ]

    def manage_infinite_cases(self) -> None:
        """
        To set infinite numpy values in data structure whereas "inf" string is lisible in the
        (.JSON) files.
        """

        for parameter, polynomials_per_layer in self.polynomials.items():

            for i_layer, polynomial in enumerate(polynomials_per_layer):

                if "inf" in polynomial:

                    self.polynomials[parameter][i_layer] = [inf]

    def save(self, name: str, path: Path) -> None:
        """
        Saves in (.JSON) file. Replace back infinite values by strings.
        """

        for parameter, polynomials_per_layer in self.polynomials.items():

            for i_layer, polynomial in enumerate(polynomials_per_layer):

                if inf in polynomial:

                    self.polynomials[parameter][i_layer] = ["inf"]

        validate_output_directory(path, "alna")
        save_base_model(obj=self.__dict__, name=name, path=path)
        self.manage_infinite_cases()

    def generate_solid_earth_numerical_model(
        self,
        name: str,
        solid_earth_parameters: SolidEarthParameters,
    ) -> SolidEarthNumericalModel:
        """
        Pre-processes the profiles and create the needed elastic symbols for integration.
        """

        # Only allowed for elastic component.
        if not (
            "v_s" in self.polynomials
            and "v_p" in self.polynomials
            and r"\rho_0" in self.polynomials
        ):

            raise NotImplementedError

        layer_models: list[LayerModel] = []
        r_limits = self.normalized_r_limits(
            radius_unit=solid_earth_parameters.model.resolved_radius_unit
        )

        if solid_earth_parameters.model.optional_crust_values:

            if self.optional_crust_values is None:

                raise ValueError("No optional crust values are defined for this profile.")

            for parameter in self.polynomials:

                value = self.optional_crust_values[parameter]

                if value is None:

                    raise ValueError(f"No optional crust value is defined for {parameter}.")

                self.polynomials[parameter][-1] = [value]

        polynomials = self.numeric_polynomials

        for i_layer, layer_name in enumerate(self.layer_names):

            layer_model = LayerModel(
                r_inf=r_limits[i_layer],
                r_sup=r_limits[i_layer + 1],
                name=layer_name,
            )
            layer_model.update_polynomials(polynomials=polynomials, i_layer=i_layer)
            layer_models.append(layer_model)

        structure = solid_earth_parameters.model.structure_parameters

        if structure.i_layer_icb is None:

            structure.i_layer_icb = min(
                layer_index
                for layer_index, layer_name in enumerate(self.layer_names)
                if "FLUID" in layer_name
            )

        if structure.i_layer_cmb is None:

            structure.i_layer_cmb = (
                max(
                    layer_index
                    for layer_index, layer_name in enumerate(self.layer_names)
                    if "FLUID" in layer_name
                )
                + 1
            )

        return SolidEarthNumericalModel(
            name=name,
            layer_models=layer_models,
            solid_earth_parameters=solid_earth_parameters,
        )
