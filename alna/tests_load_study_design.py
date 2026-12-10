"""
Checks the complete load-pipeline rheology design without numerical integration.
"""

from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from alna.collections import object_record
from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.load_study_design import (
    ASTHENOSPHERE_ALPHAS,
    ASTHENOSPHERE_DELTAS,
    INTERMEDIATE_ASTHENOSPHERE_ALPHAS,
    INTERMEDIATE_ASTHENOSPHERE_DELTAS,
    INTERMEDIATE_MANTLE_ALPHAS,
    MANTLE_ALPHAS,
    MANTLE_UPPER_TIME_SECONDS,
    REFERENCE_ASTHENOSPHERE_ALPHA,
    REFERENCE_MANTLE_ALPHAS,
    RHEOLOGY_AXES,
    Scope,
    build_recipe,
    packets,
    reference_recipe,
    selected_profiles,
)
from alna.studies import plan_study, prepare_study, read_recipe

ROOT = Path(__file__).resolve().parent


@pytest.mark.parametrize("scope, samples", [("test", 10), ("intermediate", 40), ("full", 40)])
def test_pipeline_rheology_inventory(scope: Scope, samples: int) -> None:
    """
    Preserves every requested profile/viscosity/packet combination and one elastic control.
    """

    recipe = build_recipe(
        read_recipe(ROOT / "examples/coarse_study.json"),
        ROOT / "solid_earth_model_profile_descriptions",
        scope,
        f"pipeline-{scope}",
    )
    axes = RHEOLOGY_AXES[scope]
    attenuation, viscosity, overrides, transient = (
        len(axes.attenuations),
        len(axes.viscosities),
        len(axes.overrides),
        len(packets(scope)),
    )
    expected = {
        (True, True): attenuation * viscosity * overrides * transient,
        (False, True): attenuation * transient,
        (True, False): viscosity * overrides,
    }

    if scope == "test":

        expected = {(True, True): expected[True, True]}

    count = sum(expected.values())
    assert len(recipe.rheologies) == count
    assert len(recipe.elastic_references) == 1
    assert len({row.name for row in recipe.rheologies}) == count
    assert (
        Counter(
            (row.components.viscous_component, row.components.transient_component)
            for row in recipe.rheologies
        )
        == expected
    )
    labels = tuple(packet.name for packet in packets(scope))
    names = {
        f"{attenuation}-{viscosity}-"
        f"{'unchanged' if override is None else f'{override:.0e}'.replace('+', '')}-{packet}"
        for attenuation, viscosity, override, packet in product(
            axes.attenuations, axes.viscosities, axes.overrides, labels
        )
    }
    names.update(
        f"transient-{attenuation}-{packet}"
        for attenuation, packet in product(axes.attenuations, labels)
    )
    names.update(
        f"viscous-{viscosity}-"
        f"{'unchanged' if override is None else f'{override:.0e}'.replace('+', '')}"
        for viscosity, override in product(axes.viscosities, axes.overrides)
    )

    if scope == "test":

        names = {name for name in names if not name.startswith(("transient-", "viscous-"))}

    assert {row.name for row in recipe.rheologies} == names

    for row in recipe.rheologies:

        if not row.components.viscous_component:

            assert all(parameter.unit in ("1", "s") for parameter in row.parameters)
            assert row.profiles is not None and row.profiles.viscous.path.endswith("/VM7.json")

        if not row.components.transient_component:

            assert all(parameter.unit == "Pa s" for parameter in row.parameters)
            assert row.profiles is not None
            assert row.profiles.attenuation.path.endswith("/PREM.json")

    assert (
        recipe.integration.compute_partials is False and recipe.integration.compute_tides is False
    )
    assert all(len(periods) == samples for periods in recipe.periods_years.values())
    np.testing.assert_allclose(
        next(iter(recipe.periods_years.values())), np.geomspace(0.01, 10000, samples)
    )
    degrees = sorted(int(degree) for degree in recipe.periods_years)

    if scope == "test":

        assert degrees == list(range(1, 9))

    else:

        assert degrees == [*range(1, 20), *range(20, 50, 2), *range(50, 96, 5), 96]

    assert all(
        "LITHOSPHERE" not in parameter.symbol
        for row in recipe.rheologies
        for parameter in row.parameters
    )
    plan = plan_study(recipe)
    assert plan.task_count == count + 1
    assert len({task.task_id for task in plan.tasks}) == count + 1
    assert (
        sum(
            not task.components.viscous_component and not task.components.transient_component
            for task in plan.tasks
        )
        == 1
    )
    assert all(len(periods) == 1 for periods in plan.tasks[0].periods_years.values())


@pytest.mark.parametrize(
    "scope, viscosities",
    [
        ("test", ("VM7", "Caron")),
        ("intermediate", ("VM7", "Caron")),
        ("full", ("VM7", "Lau", "Caron")),
    ],
)
def test_selected_profile_axes(scope: Scope, viscosities: tuple[str, ...]) -> None:
    """
    Retains A2 throughout the sweeps and the approved V2/V3 viscosity selections.
    """

    axes = RHEOLOGY_AXES[scope]
    assert axes.attenuations == ("PREM", "Resovsky")
    assert axes.viscosities == viscosities


def test_two_layer_cartesian_packets() -> None:
    """
    Includes every configured asthenospheric pair and bounded mantle exponent.
    """

    choices = packets("full")
    assert len(ASTHENOSPHERE_ALPHAS) == len(set(ASTHENOSPHERE_ALPHAS))
    assert (
        len(choices) == (len(ASTHENOSPHERE_ALPHAS) * len(ASTHENOSPHERE_DELTAS) * len(MANTLE_ALPHAS))
        and len(packets("test")) == 1
    )
    assert packets("test")[0].name == "uniform"
    assert all(packet.name.startswith("two_layer-") for packet in choices)
    assert {
        (packet.asthenosphere_alpha, packet.asthenosphere_delta, packet.mantle_alpha)
        for packet in choices
    } == {
        (alpha, delta, mantle)
        for alpha in ASTHENOSPHERE_ALPHAS
        for delta in ASTHENOSPHERE_DELTAS
        for mantle in MANTLE_ALPHAS
    }
    assert all(packet.mantle_delta == 0 for packet in choices)


def test_intermediate_two_layer_subset() -> None:
    """
    Pins the requested two-layer subset and physical one-second reference time.
    """

    choices = packets("intermediate")
    expected = set(
        product(
            INTERMEDIATE_ASTHENOSPHERE_ALPHAS,
            INTERMEDIATE_ASTHENOSPHERE_DELTAS,
            INTERMEDIATE_MANTLE_ALPHAS,
        )
    )
    actual = {
        (packet.asthenosphere_alpha, packet.asthenosphere_delta, packet.mantle_alpha)
        for packet in choices
    }
    assert actual == expected and len(choices) == len(expected)
    assert all(packet.mantle_delta == 0 for packet in choices)
    assert set(choices) <= set(packets("full"))
    recipe = build_recipe(
        read_recipe(ROOT / "examples/coarse_study.json"),
        ROOT / "solid_earth_model_profile_descriptions",
        "intermediate",
        "two-layer-subset",
    )
    assert all(not row.components.use_adimensionalization_tau_0 for row in recipe.rheologies)


@pytest.mark.parametrize("scope", ["test", "intermediate", "full"])
@pytest.mark.parametrize("mantle_alpha", REFERENCE_MANTLE_ALPHAS)
def test_fixed_reference_rheology(scope: Scope, mantle_alpha: float) -> None:
    """
    Keeps the confirmed two-layer reference even when integration sampling is reduced.
    """

    base = read_recipe(ROOT / "examples/coarse_study.json")
    recipe = reference_recipe(
        base,
        ROOT / "solid_earth_model_profile_descriptions",
        scope,
        "fixed-reference",
        f"PREM-VM7-3e19-reference-mantle-{str(mantle_alpha).replace(".", "p")}",
    )
    assert len(recipe.rheologies) == len(recipe.elastic_references) == 1
    assert recipe.rheologies[0].components.viscous_component
    assert recipe.rheologies[0].components.transient_component
    assert {parameter.value for parameter in recipe.rheologies[0].parameters} == {
        REFERENCE_ASTHENOSPHERE_ALPHA,
        5,
        mantle_alpha,
        0,
        3e19,
        MANTLE_UPPER_TIME_SECONDS,
    }
    assert max(int(degree) for degree in recipe.periods_years) == (8 if scope == "test" else 96)

    with pytest.raises(ValueError, match="exactly one"):

        reference_recipe(
            base,
            ROOT / "solid_earth_model_profile_descriptions",
            scope,
            "invalid",
            "absent",
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_reference_time_is_pinned_in_design(legacy: bool) -> None:
    """
    Forwards the sweep choice to transient rows and changes their scientific identities.
    """

    base = read_recipe(ROOT / "examples/coarse_study.json")
    profiles = ROOT / "solid_earth_model_profile_descriptions"
    recipe = build_recipe(base, profiles, "test", "tau-choice", legacy)
    default = build_recipe(base, profiles, "test", "tau-choice", False)

    for row in recipe.rheologies:

        assert row.components.use_adimensionalization_tau_0 == (
            legacy and row.components.transient_component
        )
    selected_ids = [task.task_id for task in plan_study(recipe).tasks]
    default_ids = [task.task_id for task in plan_study(default).tasks]
    assert (selected_ids == default_ids) is (not legacy)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("two_layer", [False, True])
def test_group_reference_times_are_independent(uniform: bool, two_layer: bool) -> None:
    """
    Keeps uniform and two-layer choices independent in full and transient-only families.
    """

    base = read_recipe(ROOT / "examples/coarse_study.json")
    profiles = ROOT / "solid_earth_model_profile_descriptions"
    recipe = build_recipe(
        base,
        profiles,
        "full",
        "group-times",
        True,
        uniform_use_adimensionalization_tau_0=uniform,
        two_layer_use_adimensionalization_tau_0=two_layer,
    )

    for row in recipe.rheologies:

        expected = (
            (uniform if row.name.endswith("-uniform") else two_layer)
            if row.components.transient_component
            else False
        )
        assert row.components.use_adimensionalization_tau_0 is expected
    reference = reference_recipe(
        base,
        profiles,
        "test",
        "group-reference",
        f"PREM-VM7-3e19-reference-mantle-{str(REFERENCE_MANTLE_ALPHAS[0]).replace(".", "p")}",
        True,
        uniform_use_adimensionalization_tau_0=uniform,
        two_layer_use_adimensionalization_tau_0=two_layer,
    )
    assert reference.rheologies[0].components.use_adimensionalization_tau_0 is two_layer


@pytest.mark.parametrize("viscous", ["VM7", "VM5a", "Lambeck", "Lau", "Caron"])
@pytest.mark.parametrize("attenuation", ["PREM", "Resovsky", "QM1", "QL6", "PAR3P"])
def test_independent_component_layering(tmp_path: Path, viscous: str, attenuation: str) -> None:
    """
    Prepares independently layered components against one unchanged elastic reference.
    """

    recipe = build_recipe(
        read_recipe(ROOT / "examples/coarse_study.json"),
        ROOT / "solid_earth_model_profile_descriptions",
        "test",
        "independent-layering",
        True,
    )
    row = replace(
        recipe.rheologies[0],
        profiles=selected_profiles(
            ROOT / "solid_earth_model_profile_descriptions", attenuation, viscous
        ),
    )
    study = prepare_study(replace(recipe, rheologies=(row,)), tmp_path / "study")
    tasks = [object_record(study.root / f"tasks/{task_id}.json") for task_id in study.task_ids]
    assert tasks[0]["compatibility"] == tasks[1]["compatibility"]
    assert tasks[1]["components"] != tasks[0]["components"]


@pytest.mark.parametrize("scope", ["test", "intermediate", "full"])
def test_upper_time_recipe_parameters(scope: Scope, tmp_path: Path) -> None:
    """
    Prepares bounded mantle profiles while preserving the uniform Delta-based spectrum.
    """

    recipe = build_recipe(
        read_recipe(ROOT / "examples/coarse_study.json"),
        ROOT / "solid_earth_model_profile_descriptions",
        scope,
        f"upper-time-{scope}",
    )
    selected = next(row for row in recipe.rheologies if row.components.transient_component)
    parameters = {parameter.symbol: parameter for parameter in selected.parameters}
    upper = parameters[r"\tau_h^{NON-ASTH-MANTLE_0}"]
    assert upper.unit == "s"
    assert upper.value == (0.0 if selected.name.endswith("-uniform") else MANTLE_UPPER_TIME_SECONDS)
    study = prepare_study(replace(recipe, rheologies=(selected,)), tmp_path / "study")
    model = load_solid_earth_numerical_model(study.task_ids[-1], path=study.root / "models")
    mantle = [layer for layer in model.layer_models if "NON-ASTH-MANTLE" in layer.name]
    assert mantle and all(layer.polynomials[r"\tau_h"] == [upper.value] for layer in mantle)


@pytest.mark.parametrize("alpha", REFERENCE_MANTLE_ALPHAS)
def test_reference_upper_time_selection(alpha: float) -> None:
    """
    Pins the independent reference to the prescribed mantle endpoint.
    """

    recipe = reference_recipe(
        read_recipe(ROOT / "examples/coarse_study.json"),
        ROOT / "solid_earth_model_profile_descriptions",
        "test",
        "bounded-reference",
        f"PREM-VM7-3e19-reference-mantle-{str(alpha).replace('.', 'p')}",
    )
    upper = next(
        parameter
        for parameter in recipe.rheologies[0].parameters
        if parameter.symbol == r"\tau_h^{NON-ASTH-MANTLE_0}"
    )
    assert upper.value == MANTLE_UPPER_TIME_SECONDS and upper.unit == "s"
