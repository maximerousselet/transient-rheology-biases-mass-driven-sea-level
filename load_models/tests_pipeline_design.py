"""
Checks exact load-pipeline axes and the restored legacy LIA amplitude rule.
"""

import json
from dataclasses import replace
from itertools import product as cartesian_product
from pathlib import Path

import numpy as np
import pytest

from load_models.contracts import TimePolicy
from load_models.history_time import SECONDS_PER_YEAR, product_time_policy
from load_models.inputs import bundled_sources
from load_models.pipeline_design import CASES as PIPELINE_CASES
from load_models.pipeline_design import (
    HARMONIC_LIMITS,
    PRODUCT_SELECTIONS,
    ReferenceLoad,
    Scope,
    build_recipes,
    build_sweep_recipes,
    legacy_lia,
)
from load_models.study_recipe import CASES, GRACE_SOLUTIONS, expand_hypotheses, read_recipe
from load_models.study_records import file_ref, wire
from load_models.workflow_inputs import source_product_files


@pytest.mark.parametrize("product", tuple(GRACE_SOLUTIONS.values()))
def test_product_time_mesh(product: str) -> None:
    """
    Coarsens every trend while preserving the configured monthly MSSA policy.
    """

    monthly = TimePolicy(SECONDS_PER_YEAR / 12)
    coarse = product_time_policy(monthly, product, "trend")
    assert coarse == replace(monthly, time_step_seconds=SECONDS_PER_YEAR / 3)
    assert product_time_policy(monthly, "filled_mssa") is monthly


@pytest.mark.parametrize(
    "scope, products",
    [
        ("test", ("csr_ddk5", "jpl_ddk5")),
        ("intermediate", ("csr_ddk5", "uniform_ddk5")),
        ("full", ("csr_ddk5", "jpl_ddk5", "gfz_ddk5", "uniform_ddk5", "filled_mssa")),
    ],
)
def test_complete_load_design(scope: Scope, products: tuple[str, ...]) -> None:
    """
    Expands every target/product/history/LIA case without replacing pinned processing inputs.
    """

    path = Path(__file__).parent / "examples/coarse_study.json"
    template = read_recipe(path)
    source = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    pinned = replace(file_ref(source.path, source.path.parent, source.role), path=str(source.path))
    template = replace(template, sources=replace(template.sources, frederikse_csv=pinned))
    recipes = build_recipes(template, scope, "pipeline", template.collection, ("elastic", "target"))
    target_ids = tuple((f"target-{index}", "elastic") for index in range(2))
    inventories = [expand_hypotheses(recipe, target_ids) for recipe in recipes]

    for recipe, inventory in zip(recipes, inventories):

        expected = {
            (target, reference, pair.product, pair.mode, lia.name, CASES[case])
            for (target, reference), pair, lia, case in cartesian_product(
                target_ids, recipe.product_modes, recipe.lia, recipe.frederikse
            )
        }
        actual = [
            (
                row.target_id,
                row.elastic_reference_id,
                row.product.selector,
                row.mode,
                row.lia.name,
                row.frederikse_canonical,
            )
            for row in inventory
        ]
        assert len(actual) == len(set(actual))
        assert set(actual) == expected
    assert [recipe.frederikse for recipe in recipes] == [
        (requested,) for requested, unused_canonical in PIPELINE_CASES
    ]
    assert all(recipe.target_ids == ("elastic", "target") for recipe in recipes)
    assert all(recipe.spatial.harmonic_limit == HARMONIC_LIMITS[scope] for recipe in recipes)
    assert all(pair.mode == "trend" for recipe in recipes for pair in recipe.product_modes)
    assert all(not lia.enabled or lia.amplitude_mm < 0 for recipe in recipes for lia in recipe.lia)
    assert all(recipe.sources == template.sources for recipe in recipes)
    assert {pair.product for pair in recipes[0].product_modes} == set(products)
    assert PRODUCT_SELECTIONS[scope] == products


def test_legacy_lia_rule() -> None:
    """
    Recovers the signed legacy ramp from a known historical slope, independently of its offset.
    """

    years = np.arange(1900, 2019, dtype=float)
    choice = legacy_lia(years, 2 * (years - 1900) + 17)
    assert (choice.start_year, choice.end_year) == (1300, 1400)
    assert choice.amplitude_mm == pytest.approx(-50)


@pytest.mark.parametrize("scope", ["test", "full"])
def test_reference_load_sweep(scope: Scope) -> None:
    """
    Keeps MSSA monthly, mean history and LIA off while including the elastic rheology target.
    """

    template = read_recipe(Path(__file__).parent / "examples/coarse_study.json")
    source = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    pinned = replace(file_ref(source.path, source.path.parent, source.role), path=str(source.path))
    template = replace(template, sources=replace(template.sources, frederikse_csv=pinned))
    reference = ReferenceLoad("filled_mssa", "monthly", "mean", False)
    recipes = build_sweep_recipes(
        template, scope, "fixed-load", template.collection, ("elastic", "target"), reference
    )
    assert len(recipes) == 1
    selected = recipes[0]
    assert selected.frederikse == ("mean",)
    assert len(selected.lia) == 1 and selected.lia[0].enabled is False
    assert [(pair.product, pair.mode) for pair in selected.product_modes] == [
        ("filled_mssa", "monthly")
    ]
    assert selected.target_ids == ("elastic", "target")
    assert selected.spatial.harmonic_limit == HARMONIC_LIMITS[scope]
    assert len(expand_hypotheses(selected, (("elastic", "elastic"), ("target", "elastic")))) == 2

    with pytest.raises(ValueError):

        build_sweep_recipes(
            template,
            scope,
            "invalid",
            template.collection,
            reference=replace(reference, product="csr_ddk5"),
        )


def test_recipe_threshold_hyperparameter(tmp_path: Path) -> None:
    """
    Accepts a nondefault fixed threshold in study recipes and includes it in scientific identity.
    """

    template = read_recipe(Path(__file__).parent / "examples/coarse_study.json")
    changed = replace(template, spatial=replace(template.spatial, threshold_mm_per_year=6.0))
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps(wire(changed)), encoding="utf-8")
    restored = read_recipe(path)
    assert restored.spatial.threshold_mm_per_year == 6.0
    targets = (("target", "elastic"),)
    before = {row.task_id for row in expand_hypotheses(template, targets)}
    after = {row.task_id for row in expand_hypotheses(restored, targets)}
    assert before.isdisjoint(after)


def test_uniform_is_a_product_axis() -> None:
    """
    Expands CSR, JPL and uniform as three peers, without a separate spatial hypothesis axis.
    """

    path = Path(__file__).parent / "examples/coarse_study.json"
    template = read_recipe(path)
    source = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    pinned = replace(file_ref(source.path, source.path.parent, source.role), path=str(source.path))
    template = replace(template, sources=replace(template.sources, frederikse_csv=pinned))
    selectors = ("csr_ddk5", "jpl_ddk5", "uniform_ddk5")
    recipes = build_recipes(template, "test", "peers", template.collection, products=selectors)

    for recipe in recipes:

        assert tuple(item.selector for item in recipe.products) == selectors
        assert "spatial_hypothesis" not in wire(recipe)
        cells = expand_hypotheses(recipe, (("target", "elastic"),))
        assert len(cells) == len(selectors) * len(recipe.lia)
        assert {cell.product.selector for cell in cells} == set(selectors)
        assert len({cell.task_id for cell in cells}) == len(cells)

    assert source_product_files(selectors) == ("CSR_DDK5.nc", "JPL_DDK5.nc")


@pytest.mark.parametrize(
    "solution,filename",
    [
        ("CSR", "CSR_DDK5.nc"),
        ("GFZ", "GFZ_DDK5.nc"),
        ("JPL", "JPL_DDK5.nc"),
        ("ITSG", "ITSG_DDK5.nc"),
        ("MSSA", "ENSEMBLE_MSSA.nc"),
        ("UNIFORM", "CSR_DDK5.nc"),
    ],
)
def test_native_solution_dependency(solution: str, filename: str) -> None:
    """
    Resolves the named scientific solution to its actual native producer file.
    """

    assert source_product_files((GRACE_SOLUTIONS[solution],)) == (filename,)
