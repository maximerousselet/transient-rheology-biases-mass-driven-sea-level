"""
Compares complete reduced pipeline products after transfer without reopening producer paths.
"""

from itertools import product as cartesian_product
from pathlib import Path

from .contracts import CompactRunResult
from .products import digest_file, payload_digest, read_payload, verify_publication_association
from .study_recipe import CASES, LoadStudyRecipe, decode_recipe, decode_recipes, read_recipe
from .study_records import canonical, mapping, owned_path, read_json, strings, wire
from .workflow_revisions import current_revision

__all__ = [
    "pipeline_products",
    "pipeline_studies",
    "scientific_key",
    "saved_product",
    "compare_pipelines",
    "reference_values",
]


def scientific_key(record: dict[str, object]) -> str:
    """
    Identifies a portable load combination independently of task and source-machine names.
    """

    return canonical(record).decode()


def pipeline_studies(root: Path) -> dict[Path, LoadStudyRecipe]:
    """
    Checks completion summaries against the saved configuration, including omitted studies.
    """

    root = current_revision(root)
    completion = mapping(read_json(root / "pipeline-completion.json"))

    if completion.get("scope") != "test" or completion.get("ocean_mean_trends_only", False):

        raise ValueError("Comparison requires completed coarse full-export studies.")
    configurations = tuple((root / "configuration").glob("*.json"))
    recipes = [read_recipe(path) for path in configurations]
    expected = {recipe.study: recipe for recipe in recipes}

    if (root / "revision.json").exists():

        configuration = mapping(mapping(read_json(root / "revision.json"))["configuration"])
        pinned = decode_recipes(configuration["recipes"])

        if {row.study: row for row in pinned} != expected:

            raise ValueError("Study configurations differ from the pinned execution revision.")
    studies = completion.get("studies")

    if not expected or len(expected) != len(recipes) or not isinstance(studies, list):

        raise ValueError("Pipeline requires uniquely named saved study configurations.")
    actual = {}

    for item in studies:

        study = mapping(item)
        name = str(study["study"])

        if name in actual or name not in expected or study.get("state") != "completed":

            raise ValueError("Completed studies differ from saved pipeline configuration.")
        recipe = expected[name]

        if recipe.target_ids == "all":

            raise ValueError("Saved pipeline configuration must pin target identities.")
        count = (
            len(recipe.target_ids)
            * len(recipe.product_modes)
            * len(recipe.frederikse)
            * len(recipe.lia)
        )

        if study.get("task_count") != count:

            raise ValueError("Completed task count differs from saved study axes.")
        actual[name] = count

    if actual.keys() != expected.keys() or completion.get("load_tasks") != sum(actual.values()):

        raise ValueError("Pipeline completion differs from saved study inventory.")
    return {owned_path(root, name): recipe for name, recipe in expected.items()}


def pipeline_products(root: Path) -> dict[str, Path]:
    """
    Requires exactly the Cartesian combinations declared by the run's saved recipes.
    """

    products: dict[str, Path] = {}

    for directory, recipe in pipeline_studies(root).items():

        study = mapping(read_json(directory / "study.json"))

        if decode_recipe(study["recipe"]) != recipe:

            raise ValueError("Study recipe differs from saved pipeline configuration.")
        tasks = strings(study["requested_task_ids"])
        expected = {
            scientific_key(
                {
                    "target_id": target,
                    "product": pair.product,
                    "mode": pair.mode,
                    "lia": wire(lia),
                    "frederikse_canonical": CASES[case],
                }
            )
            for target, pair, lia, case in cartesian_product(
                recipe.target_ids, recipe.product_modes, recipe.lia, recipe.frederikse
            )
        }
        selected = set()

        for task in tasks:

            record = mapping(read_json(owned_path(directory, f"tasks/{task}.json")))
            record["product"] = mapping(record["product"])["selector"]
            key = scientific_key(
                {
                    name: record[name]
                    for name in ("target_id", "product", "mode", "lia", "frederikse_canonical")
                }
            )

            if key in products:

                raise ValueError("Duplicate scientific case in pipeline inventory.")
            products[key] = owned_path(directory, f"completions/{task}.json")
            selected.add(key)

        if selected != expected:

            raise ValueError("Scientific cases differ from saved study axes.")
    return products


def saved_product(completion_path: Path) -> CompactRunResult:
    """
    Verifies transferred completion evidence and every payload byte without current runtime checks.
    """

    root = completion_path.parent.parent
    completion = mapping(read_json(completion_path))
    task = completion_path.stem
    attempt = owned_path(root, f"attempts/{task}/{completion['attempt_id']}")
    product = owned_path(root, str(completion["result"]))

    if not product.is_relative_to(attempt / "result"):

        raise ValueError("Product escapes its owning attempt.")

    if completion != mapping(read_json(attempt / "completion.json")):

        raise ValueError("Completion differs from its attempt evidence.")
    marker = mapping(read_json(product / "complete.json"))

    if marker["checksums_sha256"] != digest_file(product / "checksums.json"):

        raise ValueError("Product inventory checksum differs from its completion marker.")
    result = read_payload(product)

    if not isinstance(result, CompactRunResult):

        raise ValueError("Comparison requires compact schema 2 products.")

    if marker["spec_sha256"] != payload_digest(result.spec) or completion[
        "scientific_identity"
    ] != payload_digest(result.spec.scientific):

        raise ValueError("Scientific identity differs from saved completion evidence.")

    verify_publication_association(completion, marker, result.spec.scientific, False)
    return result


def compare_pipelines(local: Path, cluster: Path) -> list[str]:
    """
    Returns all exact scientific mismatches while keeping only one product pair in memory.
    """

    first, second = pipeline_products(local), pipeline_products(cluster)

    if first.keys() != second.keys():

        raise ValueError("Local and cluster scientific case inventories differ.")
    differences = []

    for key, path in first.items():

        left, right = saved_product(path), saved_product(second[key])

        for name in ("geometry", "sampling", "payload", "normalization"):

            if payload_digest(getattr(left, name)) != payload_digest(getattr(right, name)):

                differences.append(f"{key}: {name}")

        for name in ("convention", "ewh_reference"):

            left_reference = getattr(left.reference, name)
            right_reference = getattr(right.reference, name)

            if name == "ewh_reference":

                left_reference = reference_values(left)
                right_reference = reference_values(right)

            if payload_digest(left_reference) != payload_digest(right_reference):

                differences.append(f"{key}: {name}")

        for name in ("mode", "settings"):

            if getattr(left.spec.scientific, name) != getattr(right.spec.scientific, name):

                differences.append(f"{key}: {name}")

    return differences


def reference_values(result: CompactRunResult) -> tuple[object, ...]:
    """
    Retains conversion arrays, constants and frame independently of source-machine provenance.
    """

    reference = result.reference.ewh_reference
    return (
        reference.load_potential,
        reference.earth_radius_m,
        reference.earth_density_kg_m3,
        reference.water_density_kg_m3,
        reference.reference_frame,
    )
