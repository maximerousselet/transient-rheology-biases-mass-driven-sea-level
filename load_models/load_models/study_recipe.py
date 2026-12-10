"""
Freezes explicit load hypotheses without numerical execution or hidden scientific defaults.
"""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from .contracts import (
    HarmonicConvention,
    HistoryMethod,
    LoadMode,
    NormalizationPolicy,
    SpatialPolicy,
    TimePolicy,
)
from .inputs import bundled_ensemble
from .response_io import REFERENCE_FRAME
from .study_records import FileRef, Json, decode, digest, identity, mapping, read_json, wire

GRACE_SOLUTIONS = {
    "CSR": "csr_ddk5",
    "GFZ": "gfz_ddk5",
    "JPL": "jpl_ddk5",
    "ITSG": "itsg_ddk5",
    "MSSA": "filled_mssa",
    "UNIFORM": "uniform_ddk5",
}
PRODUCTS = tuple(GRACE_SOLUTIONS.values())
CASES = {"min": "lower", "lower": "lower", "mean": "mean", "max": "upper", "upper": "upper"}


__all__ = [
    "GRACE_SOLUTIONS",
    "native_product_selector",
    "EwhRecipe",
    "Product",
    "ProductMode",
    "available_products",
    "Lia",
    "Sources",
    "RecipeIdentity",
    "RecipeAxes",
    "LoadStudyRecipe",
    "UniformContinentalRecipe",
    "decode_recipe",
    "valid_name",
    "resolve_refs",
    "read_recipe",
    "decode_recipes",
    "HypothesisIdentity",
    "Hypothesis",
    "expand_hypotheses",
]


@dataclass(frozen=True)
class EwhRecipe:
    """
    Pins the original load-potential conversion reference and dimensional constants.
    """

    source: FileRef
    variable: str
    earth_radius_m: float
    earth_density_kg_m3: float
    water_density_kg_m3: float
    reference_frame: str

    def __post_init__(self) -> None:
        """
        Requires explicit positive constants and reference interpretation.
        """

        if min(self.earth_radius_m, self.earth_density_kg_m3, self.water_density_kg_m3) <= 0:

            raise ValueError("EWH reference constants must be positive.")

        if not self.variable.strip() or not self.reference_frame.strip():

            raise ValueError("EWH reference variable and frame are required.")


@dataclass(frozen=True)
class Product:
    """
    Associates one producer export with original conversion and correction declarations.
    """

    selector: str
    source: FileRef
    producer_record: FileRef
    ewh_reference: EwhRecipe
    declarations: FileRef


def native_product_selector(selector: str) -> str:
    """
    Resolves artificial solutions to their native input dependency without changing product axes.
    """

    if selector not in PRODUCTS:

        raise ValueError(f"Unsupported GRACE product: {selector}.")

    return "csr_ddk5" if selector == "uniform_ddk5" else selector


def available_products(products: tuple[Product, ...]) -> dict[str, Product]:
    """
    Exposes the artificial uniform solution using the pinned CSR DDK5 producer references.
    """

    available = {product.selector: product for product in products}

    if "uniform_ddk5" not in available and "csr_ddk5" in available:

        available["uniform_ddk5"] = replace(available["csr_ddk5"], selector="uniform_ddk5")

    return available


@dataclass(frozen=True)
class ProductMode:
    """
    Requests a supported explicit product/mode pair.
    """

    product: str
    mode: LoadMode


@dataclass(frozen=True)
class Lia:
    """
    Declares a signed optional pre-1900 load ramp in millimetres.
    """

    name: str
    enabled: bool
    start_year: float | None
    end_year: float | None
    amplitude_mm: float

    def __post_init__(self) -> None:
        """
        Requires complete dates and nonzero amplitude only when enabled.
        """

        valid_name(self.name)

        if self.enabled:

            if (
                self.start_year is None
                or self.end_year is None
                or not self.start_year < self.end_year <= 1900
                or self.amplitude_mm == 0
            ):

                raise ValueError("LIA-on requires ordered pre-1900 dates and signed amplitude.")

        elif self.start_year is not None or self.end_year is not None or self.amplitude_mm != 0:

            raise ValueError("LIA-off requires null dates and zero amplitude.")


@dataclass(frozen=True)
class Sources:
    """
    Pins historical, pole, geographic and filter source bytes.
    """

    frederikse_csv: FileRef
    pole_c01: FileRef
    spatial_geometry: FileRef
    ddk5_kernel: FileRef
    ddk7_kernel: FileRef


@dataclass(frozen=True)
class RecipeIdentity:
    """
    Names the versioned portable recipe.
    """

    schema: Literal["load.study.recipe/v1"]
    study: str


@dataclass(frozen=True)
class RecipeAxes(RecipeIdentity):
    """
    Carries the ordered explicit hypothesis axes.
    """

    collection: FileRef
    target_ids: Literal["all"] | tuple[str, ...]
    products: tuple[Product, ...]
    product_modes: tuple[ProductMode, ...]
    frederikse: tuple[Literal["min", "mean", "max", "lower", "upper"], ...]
    lia: tuple[Lia, ...]


@dataclass(frozen=True)
class LoadStudyRecipe(RecipeAxes):
    """
    Carries the exact v1 recipe with every scientific policy explicit.
    """

    time: TimePolicy
    spatial: SpatialPolicy
    convention: HarmonicConvention
    normalization: NormalizationPolicy
    initial_normalization: float
    sources: Sources
    history_method: HistoryMethod = "percentile"

    def __post_init__(self) -> None:
        """
        Rejects duplicate axes, unsupported pairs and changes to the approved policy.
        """

        valid_name(self.study)

        if self.history_method not in ("percentile", "sigma", "minmax", "conservative"):

            raise ValueError("History method must be percentile, sigma, minmax or conservative.")
        axes = (
            tuple(product.selector for product in self.products),
            self.product_modes,
            tuple(CASES[case] for case in self.frederikse),
            tuple(row.name for row in self.lia),
        )

        for axis in axes:

            if not axis or len(set(axis)) != len(axis):

                raise ValueError("Hypothesis axes must be nonempty and unique, including aliases.")

        if self.target_ids != "all" and (
            not self.target_ids or len(set(self.target_ids)) != len(self.target_ids)
        ):

            raise ValueError("Target inventory must be nonempty and unique.")

        if set(axes[0]) != {pair.product for pair in self.product_modes}:

            raise ValueError("Product declarations and requested pairs must match exactly.")

        for pair in self.product_modes:

            if pair.product not in PRODUCTS or (
                pair.mode == "monthly" and pair.product != "filled_mssa"
            ):

                raise ValueError("Unsupported product/mode pair.")

        scientific_lia = [
            digest({key: value for key, value in wire(row).items() if key != "name"})
            for row in self.lia
        ]

        if len(set(scientific_lia)) != len(scientific_lia):

            raise ValueError("Duplicate scientific LIA recipes.")

        policies = (
            self.time.time_step_seconds > 0,
            self.time.bridge_years > 0,
            self.time.plateau_start_year < 1900,
            self.spatial.harmonic_limit >= 2,
            self.spatial.conditioning_relative_error_budget > 0,
            self.spatial.threshold_mm_per_year > 0,
            self.normalization == NormalizationPolicy(),
            self.initial_normalization > 0,
            self.convention.reference_frame == REFERENCE_FRAME,
        )

        if not all(policies):

            raise ValueError("Invalid explicit numerical policy or unsupported convention.")

        for row in self.lia:

            if row.start_year is not None and row.start_year < self.time.plateau_start_year:

                raise ValueError("LIA starts before the physical plateau.")


def valid_name(value: str) -> None:
    """
    Requires a safe user-facing study or recipe name.
    """

    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) is None:

        raise ValueError("Invalid study or recipe name.")


def resolve_refs(value: Json, parent: Path) -> Json:
    """
    Binds only FileRef paths relative to the configuration, leaving labels intact.
    """

    if isinstance(value, dict):

        result = {key: resolve_refs(item, parent) for key, item in value.items()}

        if set(result) == {"path", "sha256", "size_bytes", "role", "citation", "transformations"}:

            path = result["path"]

            if not isinstance(path, str):

                raise ValueError("FileRef.path must be a string.")

            result["path"] = str((parent / path).resolve())

        return result

    if isinstance(value, list):

        return [resolve_refs(item, parent) for item in value]

    return value


@dataclass(frozen=True)
class UniformContinentalRecipe(LoadStudyRecipe):
    """
    Adds an explicit experiment discriminator without changing historical recipe identities.
    """

    spatial_hypothesis: Literal["uniform_continents/v1"] = "uniform_continents/v1"


def decode_recipe(value: Json) -> LoadStudyRecipe:
    """
    Decodes the explicit continental experiment extension or the unchanged ordinary recipe.
    """

    record = mapping(value)
    return (
        decode(UniformContinentalRecipe, record)
        if "spatial_hypothesis" in record
        else decode(LoadStudyRecipe, record)
    )


def read_recipe(path: Path) -> LoadStudyRecipe:
    """
    Decodes the exact v1 recipe relative to its own file, without requiring input existence.
    """

    try:

        record = mapping(resolve_refs(read_json(path), path.resolve().parent))
        record.setdefault("history_method", "percentile")
        return decode_recipe(record)

    except ValueError as error:

        raise ValueError(f"{path}: {error}.") from error


def decode_recipes(value: Json) -> tuple[LoadStudyRecipe, ...]:
    """
    Decodes a nonempty uniquely named inventory of pinned pipeline recipes.
    """

    if not isinstance(value, list) or not value:

        raise ValueError("Pinned pipeline recipes must be a nonempty list.")
    recipes = tuple(decode_recipe(item) for item in value)

    if len({row.study for row in recipes}) != len(recipes):

        raise ValueError("Pinned pipeline recipes must be uniquely named.")
    return recipes


@dataclass(frozen=True)
class HypothesisIdentity:
    """
    Identifies a portable target hypothesis.
    """

    task_id: str
    target_id: str
    elastic_reference_id: str


@dataclass(frozen=True)
class Hypothesis(HypothesisIdentity):
    """
    Freezes one portable scientific identity and requested scenario label.
    """

    product: Product
    mode: LoadMode
    lia: Lia
    frederikse_requested: str
    frederikse_canonical: Literal["lower", "mean", "upper"]


def expand_hypotheses(
    recipe: LoadStudyRecipe, targets: tuple[tuple[str, str], ...]
) -> tuple[Hypothesis, ...]:
    """
    Expands all requested factors in frozen logical order without deduplication.
    """

    products = {item.selector: item for item in recipe.products}
    result = []
    policies = wire(recipe)
    common = {
        key: policies[key]
        for key in (
            "time",
            "spatial",
            "convention",
            "normalization",
            "initial_normalization",
            "sources",
            "history_method",
        )
    }

    if isinstance(recipe, UniformContinentalRecipe):

        common["spatial_hypothesis"] = recipe.spatial_hypothesis

    if recipe.history_method != "conservative":

        ensemble = bundled_ensemble()
        common["history_ensemble_sha256"] = ensemble.sha256

    for target, reference in sorted(targets):

        for pair in sorted(
            recipe.product_modes,
            key=lambda row: (PRODUCTS.index(row.product), row.mode == "monthly"),
        ):

            for lia in sorted(recipe.lia, key=lambda row: row.name):

                for case in ("lower", "mean", "upper"):

                    requested = next(
                        (item for item in recipe.frederikse if CASES[item] == case), None
                    )

                    if requested is None:

                        continue

                    projection = {
                        "schema": "load.study.identity/v1",
                        "target_id": target,
                        "elastic_reference_id": reference,
                        "product": wire(products[pair.product]),
                        "mode": pair.mode,
                        "lia": {key: value for key, value in wire(lia).items() if key != "name"},
                        "frederikse_canonical": case,
                        **common,
                    }
                    result.append(
                        Hypothesis(
                            "load-" + digest(identity(projection)),
                            target,
                            reference,
                            products[pair.product],
                            pair.mode,
                            lia,
                            requested,
                            case,
                        )
                    )

    return tuple(result)
