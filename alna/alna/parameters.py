"""
Defines all parameter classes.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from json import dumps
from pathlib import Path
from subprocess import run
from sys import executable
from typing import Optional, TypedDict

from numpy import floating, integer, linspace, logspace, ndarray
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from symbolic_base_models import (
    DATA_PATH,
    EARTH_RADIUS,
    MODELS,
    SolidEarthModelPart,
    save_base_model,
    validate_output_directory,
)

from .constants import (
    DEFAULT_PARAMETER_LINES_FILE_NAME,
    DEFAULT_PARAMETER_LINES_PATH,
    DEFAULT_PERIOD_TAB_PER_DEGREE_FILE_NAME,
    DEFAULT_PERIOD_TAB_PER_DEGREE_PATH,
    SOLID_EARTH_NUMERICAL_MODEL_NAME_FROM_INVERTIBLE_PARAMETERS_SEPARATOR,
    SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR,
    SOLID_EARTH_NUMERICAL_MODELS_PATH,
    WORKDIR,
)

type ParameterValues = (
    list[float]
    | NDArray[floating | integer]
    | tuple[float, float, float]
    | tuple[float, float, float, float]
)
type ParameterSpecifications = Mapping[str, ParameterValues]


class ComponentParameterValues(TypedDict, total=False):
    """
    Dictionary form of component options accepted by the model constructor.
    """

    viscous_component: bool
    transient_component: bool
    use_adimensionalization_tau_0: bool
    prescribed_attenuation: tuple[float, float] | None


class StructureParameterValues(TypedDict, total=False):
    """
    Dictionary form of structure options accepted by the model constructor.
    """

    dynamic_term: bool
    i_layer_icb: int | None
    i_layer_cmb: int | None


class ComponentParameters(BaseModel):
    """
    Options to choose rheology components to include in the model.
    Elasticity is not optional.
    """

    viscous_component: bool = False
    transient_component: bool = False
    use_adimensionalization_tau_0: bool = False
    prescribed_attenuation: tuple[float, float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


DEFAULT_COMPONENT_PARAMETERS = ComponentParameters()


class StructureParameters(BaseModel):
    """
    Defines the solid Earth model parameters usefull for y_i system integration.
    """

    dynamic_term: bool = True  # Whether to use omega^2 terms in the y_i system or not.
    # Number of layers under boundaries. If they are None: Automatic detection using elasticity
    # model layer names.
    # Number of layers under the Inner-Core Boundary.
    i_layer_icb: Optional[int] = None  # Should be >= 0.
    # Number of total layers under the Mantle-Core Boundary.
    i_layer_cmb: Optional[int] = None  # Should be >= i_layer_icb.

    @property
    def resolved_layer_indices(self) -> tuple[int, int]:
        """
        Returns core-boundary indices after layer detection has initialized them.
        """

        if self.i_layer_icb is None or self.i_layer_cmb is None:

            raise ValueError("Core-boundary layer indices have not been initialized.")

        return self.i_layer_icb, self.i_layer_cmb


DEFAULT_STRUCTURE_PARAMETERS = StructureParameters()


class SolidEarthModelParameters(BaseModel):
    """
    Parameterizes the solid Earth model.
    """

    component_parameters: ComponentParameters = DEFAULT_COMPONENT_PARAMETERS
    # Whether to use 'optional_crust_values' values specified in the component profile description
    # file or not.
    # Usefull to easily switch from ocenanic to continental crust parameters.
    optional_crust_values: Optional[bool] = None
    # Length unit (m). Will be set to the default constant if None.
    radius_unit: Optional[float] = None
    structure_parameters: StructureParameters = DEFAULT_STRUCTURE_PARAMETERS

    def __init__(
        self,
        component_parameters: ComponentParameters | ComponentParameterValues | None = None,
        optional_crust_values: Optional[bool] = None,
        radius_unit: Optional[float] = None,
        structure_parameters: StructureParameters | StructureParameterValues | None = None,
    ) -> None:

        super().__init__()

        if component_parameters is None:

            component_parameters = ComponentParameters()

        if structure_parameters is None:

            structure_parameters = StructureParameters()

        self.component_parameters = (
            component_parameters
            if isinstance(component_parameters, ComponentParameters)
            else ComponentParameters(**component_parameters)
        )
        self.optional_crust_values = (
            False if optional_crust_values is None else optional_crust_values
        )
        self.radius_unit = EARTH_RADIUS if radius_unit is None else radius_unit
        self.structure_parameters = (
            structure_parameters
            if isinstance(structure_parameters, StructureParameters)
            else StructureParameters(**structure_parameters)
        )

    @property
    def resolved_radius_unit(self) -> float:
        """
        Returns the initialized length unit in metres.
        """

        if self.radius_unit is None:

            raise ValueError("The model radius unit has not been initialized.")

        return self.radius_unit


DEFAULT_SOLID_EARTH_MODEL_PARAMETERS = SolidEarthModelParameters()


class IntegrationParameters(BaseModel):
    """
    Describes the parameters necessary for the numerical integration of the y_i system.
    """

    high_degrees_radius_sensibility: (
        float  # Integrates starting whenever x**n > high_degrees_radius_sensibility.
    ) = 1.0e-4
    minimal_radius: float = 1.0e3  # r ~= 0 km exact definition (m).
    minimal_layer_radius_factor: float = 1.0
    atol: float = 1.0e-14  # The solver keeps the local error estimates under atol + rtol * abs(yr).
    rtol: float = 1.0e-10  # See atol parameter description.


DEFAULT_SOLID_EARTH_INTEGRATION_PARAMETERS = IntegrationParameters()


class SolidEarthParameters(BaseModel):
    """
    Defines all solid Earth algorithm parameters.
    """

    model: SolidEarthModelParameters = DEFAULT_SOLID_EARTH_MODEL_PARAMETERS
    n_max: Optional[int] = None
    integration_parameters: IntegrationParameters = DEFAULT_SOLID_EARTH_INTEGRATION_PARAMETERS
    # Mantle sensitivities only; see EQUATIONS.md for core, density, and fixed-scale limitations.
    compute_partials: bool = True


DEFAULT_SOLID_EARTH_PARAMETERS = SolidEarthParameters()


# List ofthe possible non-elastic rheologies.
ALL_COMPONENT_PARAMETERS: list[ComponentParameters] = [
    ComponentParameters(
        viscous_component=True,
        transient_component=True,
    ),
    ComponentParameters(
        viscous_component=False,
        transient_component=True,
    ),
    ComponentParameters(
        viscous_component=True,
        transient_component=False,
    ),
]

# Elastic rheology.
ELASTIC_COMPONENT_PARAMETERS = ComponentParameters(
    viscous_component=False,
    transient_component=False,
)


def format_name_function(name: str, component_parameters: ComponentParameters) -> str:
    """
    Eventually renames the model for clarity and separability of tests in directories.
    """

    suffix = ""

    if not component_parameters.transient_component:

        suffix += SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR + "no_transient"

    if not component_parameters.viscous_component:

        suffix += SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR + "no_viscous"

    if (
        component_parameters.transient_component
        and component_parameters.use_adimensionalization_tau_0
    ):

        suffix += SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR + "tau_0_time_unit"

    if not name.endswith(suffix):

        name += suffix

    return name


def compose_name_with_invertible_parameters(
    name: str, parameters_to_invert: list[str], invertible_parameters_tab: list[float]
) -> str:
    """
    Builds a model name characterized by a root and invertible parameter names and values.
    """

    for parameter, value in zip(parameters_to_invert, invertible_parameters_tab):

        name = (
            name
            + SOLID_EARTH_NUMERICAL_MODEL_NAME_FROM_INVERTIBLE_PARAMETERS_SEPARATOR
            + parameter
            + f"_{value:.2e}"
        )

    return name


def build_base_name(models: dict[str, str]) -> str:
    """
    A posteriori builds the name of an already merged model.
    """

    return SOLID_EARTH_NUMERICAL_MODEL_PART_NAMES_SEPARATOR.join(models.values())


def generate_parameter_lines(
    parameters: ParameterSpecifications | None = None,
    parameter_lines_file_name: str = DEFAULT_PARAMETER_LINES_FILE_NAME,
    parameter_lines_path: Path = DEFAULT_PARAMETER_LINES_PATH,
    write: bool = True,
) -> dict[str, list[float]]:
    """
    Generates a (.JSONL) file to be read by the parallel computing script. Each line is a model run
    with a specific set of parameters.
    A list of values is kept unmodified for generation of tuplets.
    A triplet generates a linearly-spaced array.
    A quadruplet generates a log-spaced array.
    """

    if not parameters:

        parameters = {}

    parameter_lines_path.mkdir(exist_ok=True, parents=True)
    output = parameter_lines_path.joinpath(parameter_lines_file_name)

    all_parameter_values: dict[str, list[float]] = {}

    for parameter, parameter_values in parameters.items():

        if isinstance(parameter_values, (list, ndarray)):

            values = parameter_values

        elif len(parameter_values) == 3:

            start, stop, num = parameter_values
            values = linspace(start=start, stop=stop, num=int(num))

        else:

            start, stop, num, base = parameter_values
            values = logspace(start=start, stop=stop, num=int(num), base=base)
        all_parameter_values[parameter] = [float(f"{value:.2e}") for value in values]

        if len(set(all_parameter_values[parameter])) != len(all_parameter_values[parameter]):

            raise ValueError(
                f"Parameter {parameter!r} has duplicate values at three significant digits."
            )

    if write:

        with output.open("w", encoding="utf-8") as f:

            for parameter_combination in product(*list(all_parameter_values.values())):

                f.write(dumps(dict(zip(parameters.keys(), parameter_combination))) + "\n")

    return all_parameter_values


@dataclass
class LoveNumbersLauncher:
    """
    To Launch multi-parameter partial integrations in parallel.
    """

    name: str = MODELS[SolidEarthModelPart.ELASTIC.value]
    path: Path = SOLID_EARTH_NUMERICAL_MODELS_PATH
    output_path: Path = SOLID_EARTH_NUMERICAL_MODELS_PATH
    parameter_lines_file_name: str = DEFAULT_PARAMETER_LINES_FILE_NAME
    parameter_lines_path: Path = DEFAULT_PARAMETER_LINES_PATH
    period_tab_per_degree_file_name: str = DEFAULT_PERIOD_TAB_PER_DEGREE_FILE_NAME
    period_tab_per_degree_path: Path = DEFAULT_PERIOD_TAB_PER_DEGREE_PATH

    def __post_init__(self) -> None:
        """
        Keeps default launcher intermediates in the same usage category as configured outputs.
        """

        validate_output_directory(self.output_path, "alna")
        relative = (
            self.output_path.resolve().relative_to(DATA_PATH.resolve())
            if (self.output_path.resolve().is_relative_to(DATA_PATH.resolve()))
            else None
        )

        if relative is None:

            return

        root = DATA_PATH / "data" / relative.parts[1] / "alna"

        if self.parameter_lines_path == DEFAULT_PARAMETER_LINES_PATH:

            self.parameter_lines_path = root / "parameter_lines"

        if self.period_tab_per_degree_path == DEFAULT_PERIOD_TAB_PER_DEGREE_PATH:

            self.period_tab_per_degree_path = root / "period_tab_per_degree"


def launch_love_numbers_computing(
    period_tab_per_degree: Mapping[int, Sequence[float] | NDArray[floating | integer]],
    account: str = "",
    parameters: ParameterSpecifications | None = None,
    love_numbers_launcher: LoveNumbersLauncher = LoveNumbersLauncher(),
    base_command: Optional[list[str]] = None,
    wait: bool = False,
) -> None:
    """
    Saves the needed informations to prepare single/parallel run(s) and runs Love numbers computing.
    base_command should at least include --name NAME for Solid Earth model.
    """

    save_base_model(
        obj=period_tab_per_degree,
        name=love_numbers_launcher.period_tab_per_degree_file_name,
        path=love_numbers_launcher.period_tab_per_degree_path,
    )
    generate_parameter_lines(
        parameters=parameters,
        parameter_lines_file_name=love_numbers_launcher.parameter_lines_file_name,
        parameter_lines_path=love_numbers_launcher.parameter_lines_path,
    )
    run(
        args=[
            executable,
            str(WORKDIR.joinpath("exe_love_numbers_jobs_launcher.py").resolve()),
            "submit" if account else "local",
            "--name",
            love_numbers_launcher.name,
            "--path",
            str(love_numbers_launcher.path.resolve()),
            "--output_path",
            str(love_numbers_launcher.output_path.resolve()),
            "--period_tab_per_degree",
            love_numbers_launcher.period_tab_per_degree_file_name,
            "--period_tab_per_degree_path",
            str(love_numbers_launcher.period_tab_per_degree_path.resolve()),
            "--parameter_lines",
            love_numbers_launcher.parameter_lines_file_name,
            "--parameter_lines_path",
            str(love_numbers_launcher.parameter_lines_path.resolve()),
        ]
        + (["--account", account] if account else [])
        + (["--wait"] if account and wait else [])
        + (["--verify_output"] if wait else [])
        + (base_command if base_command else []),
        cwd=str(WORKDIR.resolve()),
        check=True,
    )
