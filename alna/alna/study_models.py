"""
Plans explicit scientific selections and prepares existing ALNA model inputs.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from symbolic_base_models import SolidEarthModelPart

from .parameters import (
    ComponentParameters,
    IntegrationParameters,
    SolidEarthModelParameters,
    SolidEarthParameters,
    StructureParameters,
)
from .solid_earth_model import SolidEarthModelDescription, SolidEarthNumericalModel
from .study_records import (
    AlnaRecipe,
    Components,
    ElasticRecipe,
    Json,
    Model,
    Parameter,
    Profiles,
    Rheology,
    digest,
    identity,
    record,
    verify_file,
)

UNITS = {
    "v_s": "m s-1",
    "v_p": "m s-1",
    r"\rho_0": "kg m-3",
    r"\eta_m": "Pa s",
    r"\eta_k": "Pa s",
    r"\mu_{k1}": "Pa",
    r"\omega_{m-inf}": "s-1",
    r"\alpha": "1",
    r"\Delta": "1",
    r"\tau_h": "s",
    r"Q_\mu": "1",
    "c": "1",
}
ELASTIC = Components(False, False)


@dataclass(frozen=True)
class SelectionIdentity:
    """
    Identifies a named scientific row.
    """

    task_id: str
    kind: str
    name: str


@dataclass(frozen=True)
class Selection(SelectionIdentity):
    """
    Freezes a task's scientific projection before preparing files.
    """

    profiles: Profiles
    model: Model
    components: Components
    parameters: tuple[Parameter, ...]
    periods_years: dict[str, tuple[float, ...]]
    elastic_reference_id: str


@dataclass(frozen=True)
class AlnaPlan:
    """
    Carries ordered scientific selections without writing or integrating.
    """

    recipe_sha256: str
    tasks: tuple[Selection, ...]

    @property
    def task_count(self) -> int:
        """
        Returns controls plus requested rheologies.
        """

        return len(self.tasks)


def scientific_selection(
    recipe: AlnaRecipe, row: ElasticRecipe | Rheology, references: dict[str, str]
) -> Selection:
    """
    Resolves one row and hashes its exact scientific projection.
    """

    reference = isinstance(row, ElasticRecipe)
    profiles = row.profiles or recipe.profiles
    model = row.model or recipe.model
    components = ELASTIC if reference else row.components
    parameters = tuple(sorted(row.parameters, key=lambda parameter: parameter.symbol))
    periods = {
        degree: (values[:1] if components == ELASTIC else values)
        for degree, values in recipe.periods_years.items()
    }
    kind = "reference" if reference else "rheology"
    reference_id = "" if reference else references[row.elastic_reference]
    projection = record(
        {
            "schema": "alna.study.identity/v1",
            "kind": kind,
            "profiles": asdict(profiles),
            "model": asdict(model),
            "components": asdict(components),
            "parameters": [asdict(p) for p in parameters],
            "integration": asdict(recipe.integration),
            "periods_years": periods,
        }
    )

    if not reference:

        projection["elastic_reference_id"] = reference_id

    task_id = "alna-" + digest(identity(projection))

    return Selection(
        task_id,
        kind,
        row.name,
        profiles,
        model,
        components,
        parameters,
        periods,
        reference_id or task_id,
    )


def normalize_recipe_row(value: Json) -> Json:
    """
    Canonicalizes optional profile/model overrides and parameter ordering for recipe identity.
    """

    if not isinstance(value, dict):

        raise ValueError("Recipe rows must be objects.")

    for optional in ("profiles", "model"):

        if value.get(optional) is None:

            value.pop(optional, None)

    parameters = value["parameters"]
    assert isinstance(parameters, list)
    value["parameters"] = sorted(
        parameters, key=lambda item: str(item["symbol"]) if isinstance(item, dict) else ""
    )
    return value


def plan_study(recipe: AlnaRecipe) -> AlnaPlan:
    """
    Expands controls then rheologies with full, portable scientific hashes.
    """

    tasks: list[Selection] = []
    references: dict[str, str] = {}
    seen: dict[str, str] = {}
    rows: tuple[ElasticRecipe | Rheology, ...] = (
        *sorted(recipe.elastic_references, key=lambda row: row.name),
        *sorted(recipe.rheologies, key=lambda row: row.name),
    )

    for row in rows:

        selection = scientific_selection(recipe, row, references)
        task_id = selection.task_id

        if task_id in seen:

            raise ValueError(f"Duplicate scientific rows: {seen[task_id]} and {row.name}.")

        seen[task_id] = row.name

        if selection.kind == "reference":

            references[row.name] = task_id

        tasks.append(selection)

    normalized = record(asdict(recipe))

    for group in ("rheologies", "elastic_references"):

        values = normalized[group]

        if isinstance(values, list):

            normalized[group] = [normalize_recipe_row(value) for value in values]

    return AlnaPlan(digest(identity(normalized)), tuple(tasks))


def generate_model(
    selection: Selection,
    recipe: AlnaRecipe,
    root: Path,
) -> SolidEarthNumericalModel:
    """
    Builds ALNA layers from pinned profiles and applies exact physical coefficients.
    """

    integration = asdict(recipe.integration)
    integration["minimal_radius"] = integration.pop("minimal_radius_m")
    integration.pop("compute_tides")
    integration.pop("compute_partials")
    parameters = SolidEarthParameters(
        model=SolidEarthModelParameters(
            component_parameters=ComponentParameters(**asdict(selection.components)),
            optional_crust_values=selection.model.optional_crust_values,
            radius_unit=selection.model.radius_unit_m,
            structure_parameters=StructureParameters(**asdict(selection.model.structure)),
        ),
        integration_parameters=IntegrationParameters(**integration),
        compute_partials=False,
    )
    descriptions = {
        component: SolidEarthModelDescription(
            name=path.stem,
            path=path.parent,
        )
        for component, reference in vars(selection.profiles).items()
        for path in [verify_file(reference, root)]
    }
    model = descriptions["elastic"].generate_solid_earth_numerical_model(
        name=selection.task_id,
        solid_earth_parameters=parameters,
    )

    for component in SolidEarthModelPart:

        if component != SolidEarthModelPart.ELASTIC:

            model.merge(descriptions[component.value], name=selection.task_id)

    # Merging adds component names; the study identity is the sole persisted model name.
    model.name = selection.task_id
    apply_parameters(model, selection.parameters)
    return model


def apply_parameters(model: SolidEarthNumericalModel, parameters: tuple[Parameter, ...]) -> None:
    """
    Applies validated SI coefficients directly to persisted physical polynomials.
    """

    registry: dict[str, tuple[str, float]] = {}

    for layer in model.layer_models:

        for quantity, symbols in layer.parameter_symbols.items():

            if quantity not in UNITS:

                raise ValueError(f"Unknown physical unit for profile quantity {quantity}.")

            for symbol, value in zip(symbols, layer.polynomials[quantity]):

                registry[str(symbol)] = (UNITS[quantity], value)

    selected = {parameter.symbol: parameter for parameter in parameters}

    for parameter in parameters:

        if parameter.symbol not in registry or registry[parameter.symbol][0] != parameter.unit:

            raise ValueError(f"Unknown parameter or incompatible SI unit: {parameter.symbol}.")

    for layer in model.layer_models:

        for quantity, symbols in layer.parameter_symbols.items():

            layer.polynomials[quantity] = [
                selected[str(symbol)].value if str(symbol) in selected else value
                for symbol, value in zip(symbols, layer.polynomials[quantity])
            ]


def elastic_layers(model: SolidEarthNumericalModel) -> list[dict[str, Json]]:
    """
    Describes elastic material fields independently of redundant component subdivisions.
    """

    layers: list[dict[str, Json]] = []

    for layer in model.layer_models:

        coefficients = record(
            {quantity: layer.polynomials[quantity] for quantity in ("v_s", "v_p", r"\rho_0")}
        )

        if (
            layers
            and layers[-1]["r_sup"] == layer.r_inf
            and layers[-1]["coefficients"] == coefficients
        ):

            layers[-1]["r_sup"] = layer.r_sup

        else:

            layers.append(
                {"r_inf": layer.r_inf, "r_sup": layer.r_sup, "coefficients": coefficients}
            )

    return layers


def elastic_evidence(model: SolidEarthNumericalModel, selection: Selection) -> dict[str, Json]:
    """
    Associates an elastic control by material fields without comparing merged discretizations.
    """

    settings = record(model.solid_earth_parameters.model.model_dump())
    settings.pop("component_parameters")
    projection = record(
        {
            "schema": "alna.elastic.structure/v2",
            "elastic_profile": asdict(selection.profiles.elastic),
            "model": settings,
            "integration": model.solid_earth_parameters.integration_parameters.model_dump(),
            "elastic_fields": elastic_layers(model),
        }
    )
    return {
        "schema": "alna.elastic.structure/v2",
        "elastic_structure_sha256": digest(identity(projection)),
        "compared_fields": ["elastic_profile", "model", "integration", "elastic_fields"],
    }
