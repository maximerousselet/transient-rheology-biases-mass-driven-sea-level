"""
Selects the requested load-pipeline axes using existing pinned study recipes.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .contracts import HistoryPolicy, LoadMode
from .inputs import bundled_ensemble, read_history, verify_source
from .study_recipe import Lia, LoadStudyRecipe, ProductMode, available_products
from .study_records import FileRef, decode, mapping, wire

type Scope = Literal["test", "intermediate", "full"]
CASES: tuple[tuple[Literal["min", "mean", "max"], Literal["lower", "mean", "upper"]], ...] = (
    ("min", "lower"),
    ("mean", "mean"),
    ("max", "upper"),
)

PRODUCT_SELECTIONS = {
    "test": ("csr_ddk5", "jpl_ddk5"),
    "intermediate": ("csr_ddk5", "uniform_ddk5"),
    "full": ("csr_ddk5", "jpl_ddk5", "gfz_ddk5", "uniform_ddk5", "filled_mssa"),
}
HARMONIC_LIMITS = {"test": 8, "intermediate": 96, "full": 96}

__all__ = [
    "Scope",
    "CASES",
    "PRODUCT_SELECTIONS",
    "HARMONIC_LIMITS",
    "ReferenceLoad",
    "legacy_lia",
    "build_recipes",
    "build_sweep_recipes",
    "verify_inputs",
]


@dataclass(frozen=True)
class ReferenceLoad:
    """
    Freezes one product, output mode, historical case and LIA choice for a rheology sweep.
    """

    product: str
    mode: LoadMode
    history: Literal["min", "mean", "max"]
    lia: bool


def verify_inputs(recipe: LoadStudyRecipe) -> None:
    """
    Verifies pinned load inputs before producer work, excluding its future collection.
    """

    references = [decode(FileRef, value) for value in mapping(wire(recipe.sources)).values()]

    for item in recipe.products:

        references.extend(
            (item.source, item.producer_record, item.declarations, item.ewh_reference.source)
        )

    if recipe.history_method != "conservative":

        verify_source(bundled_ensemble())

    for reference in references:

        reference.source(Path.cwd())


def legacy_lia(years: np.ndarray, history: np.ndarray) -> Lia:
    """
    Resolves the legacy 1300–1400 ramp from 0.25 times the 1900–2003 trend times 100 years.
    """

    selected = (years >= 1900) & (years < 2003)

    if selected.sum() < 2 or not np.isfinite(history).all():

        raise ValueError("Legacy LIA requires finite historical samples across 1900–2003.")

    slope = float(np.polyfit(years[selected] - 1900, history[selected], 1)[0])
    return Lia("legacy-1300-1400", True, 1300.0, 1400.0, -slope * 0.25 * 100)


def build_recipes(
    template: LoadStudyRecipe,
    scope: Scope,
    study: str,
    collection: FileRef,
    target_ids: Literal["all"] | tuple[str, ...] = "all",
    products: tuple[str, ...] | None = None,
) -> tuple[LoadStudyRecipe, ...]:
    """
    Resolves legacy LIA separately for each history case using existing fixed-amplitude recipes.
    """

    selectors = PRODUCT_SELECTIONS[scope] if products is None else products
    available = available_products(template.products)

    if not set(selectors) <= available.keys():

        raise ValueError("Pinned load template lacks requested products.")

    modes = tuple(ProductMode(selector, "trend") for selector in selectors)
    recipes = []

    for requested, canonical in CASES:

        history = read_history(
            template.sources.frederikse_csv.source(Path.cwd()),
            HistoryPolicy(canonical, None, None, 0, template.history_method),
        )
        recipes.append(
            replace(
                template,
                study=f"{study}-{requested}",
                collection=collection,
                target_ids=target_ids,
                products=tuple(available[selector] for selector in selectors),
                product_modes=modes,
                frederikse=(requested,),
                lia=(
                    Lia("off", False, None, None, 0.0),
                    legacy_lia(history.year.values, history.history_mm.values),
                ),
                spatial=replace(template.spatial, harmonic_limit=HARMONIC_LIMITS[scope]),
            )
        )

    return tuple(recipes)


def build_sweep_recipes(
    template: LoadStudyRecipe,
    scope: Scope,
    study: str,
    collection: FileRef,
    target_ids: Literal["all"] | tuple[str, ...] = "all",
    reference: ReferenceLoad | None = None,
) -> tuple[LoadStudyRecipe, ...]:
    """
    Keeps all load axes or selects one full-design load at the requested spatial sampling.
    """

    if reference is None:

        return build_recipes(template, scope, study, collection, target_ids)

    if reference.mode != "trend" and reference.product != "filled_mssa":

        raise ValueError("Monthly reference mode requires MSSA.")
    available = available_products(template.products)

    if reference.product not in available:

        raise ValueError("Pinned load template lacks the requested reference product.")
    # Construct the historical cases using the selected product alone.
    candidates = build_recipes(
        template, "full", study, collection, target_ids, (reference.product,)
    )
    selected = next(
        (recipe for recipe in candidates if recipe.frederikse == (reference.history,)), None
    )

    if selected is None:

        raise ValueError("Reference history must select min, mean or max.")

    recipe = replace(
        selected,
        spatial=replace(selected.spatial, harmonic_limit=HARMONIC_LIMITS[scope]),
        products=tuple(item for item in selected.products if item.selector == reference.product),
        product_modes=tuple(
            ProductMode(item.selector, reference.mode)
            for item in selected.products
            if item.selector == reference.product
            and (reference.mode == "trend" or item.selector == "filled_mssa")
        ),
        lia=tuple(item for item in selected.lia if item.enabled == reference.lia),
    )

    if not recipe.products or not recipe.product_modes or not recipe.lia:

        raise ValueError("Reference load choices must select an available full-pipeline variation.")

    return (recipe,)
