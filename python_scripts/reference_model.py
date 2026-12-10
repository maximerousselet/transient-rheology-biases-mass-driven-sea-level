"""
Runs one editable production-pipeline variation, optionally exporting reference intermediates.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import get_args

from alna import frozen_studies as frozen_alna
from alna import studies as alna_studies
from alna.load_study_design import Scope, reference_recipe
from alna.study_records import AlnaRecipe
from alna.study_records import runtime_identity as alna_runtime_identity
from load_models import frozen_studies as frozen_load
from load_models import studies as load_studies
from load_models.contracts import BatchPolicy, HistoryMethod, LoadMode
from load_models.pipeline_design import build_sweep_recipes, verify_inputs
from load_models.products import runtime_identity
from load_models.study_recipe import GRACE_SOLUTIONS, LoadStudyRecipe, read_recipe, valid_name
from load_models.study_records import atomic_json, file_ref, wire
from load_models.workflow_revisions import activate_revision, prepare_revision
from reference_assumptions import (
    REFERENCE_LOAD,
    REFERENCE_MANTLE_ALPHA,
    REFERENCE_RHEOLOGIES,
    REFERENCE_RHEOLOGY,
)
from study_cli import execution_request, parser_for
from symbolic_base_models import output_directory
from symbolic_base_models.execution import ExecutionRequest, workspace_python

WORKSPACE = Path(__file__).resolve().parents[1]

# Edit shared scientific choices in reference_assumptions.py.
SAVE_INTERMEDIATES = True


def main() -> int:
    """
    Previews by default; --execute runs the selected model and its required elastic control.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-template", type=Path, required=True)
    parser.add_argument("--history-method", choices=get_args(HistoryMethod))
    parser.add_argument("--grace-solution", choices=tuple(GRACE_SOLUTIONS), default="MSSA")
    parser.add_argument("--mode", choices=get_args(LoadMode), default="trend")
    parser.add_argument(
        "--alna-base", type=Path, default=WORKSPACE / "alna/examples/coarse_study.json"
    )
    parser.add_argument(
        "--mantle-alpha", choices=tuple(REFERENCE_RHEOLOGIES), default=REFERENCE_MANTLE_ALPHA
    )
    parser.add_argument("--name")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--scope", choices=("test", "full"), default="full")
    parser.add_argument("--no-save-intermediates", action="store_true")
    parser.add_argument("--include-elastic", action="store_true")
    parser.add_argument("execution", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    try:

        args.name = args.name or f"reference-model-mantle-{args.mantle_alpha.replace(".", "p")}"
        valid_name(args.name)
        controls = args.execution[1:] if args.execution[:1] == ["--"] else args.execution
        parsed = parser_for(load=True).parse_args(
            [
                "run",
                "--config",
                str(args.load_template),
                "--harmonic-width",
                str(BatchPolicy().harmonic_width),
                "--time-width",
                str(BatchPolicy().time_width),
                *controls,
            ]
        )
        workspace_python(WORKSPACE, parsed.venv)
        request = execution_request(parsed, load=True)

        if parsed.output_root is not None:

            raise ValueError("Reference roots derive from --name; --output-root is unsupported.")

        producer, recipe = reference_recipes(
            args.alna_base,
            args.load_template,
            args.name,
            args.scope,
            args.history_method,
            args.grace_solution,
            args.mode,
            REFERENCE_RHEOLOGIES[args.mantle_alpha],
        )
        save = SAVE_INTERMEDIATES and not args.no_save_intermediates
        alna_root = output_directory("alna") / "solid_earth_numerical_models" / args.name
        load_root = output_directory("load_models") / "studies" / args.name
        print(
            json.dumps(
                {
                    "rheology": producer.rheologies[0].name,
                    "product": recipe.product_modes[0].product,
                    "mode": recipe.product_modes[0].mode,
                    "history": REFERENCE_LOAD.history,
                    "history_method": recipe.history_method,
                    "lia": REFERENCE_LOAD.lia,
                    "save_intermediates": save,
                    "include_elastic": args.include_elastic,
                    "alna_root": str(alna_root),
                    "load_root": str(load_root),
                }
            )
        )

        if not args.execute or request.dry_run:

            return 0

        execute_reference(
            producer, recipe, request, alna_root, load_root, save, args.include_elastic
        )

    except (OSError, ValueError, RuntimeError, StopIteration) as error:

        print(f"reference_model: {error}", file=sys.stderr)
        return 1

    return 0


def reference_recipes(
    alna_base: Path,
    load_template: Path,
    name: str,
    scope: Scope = "full",
    history_method: HistoryMethod | None = None,
    grace_solution: str = "MSSA",
    mode: LoadMode = "trend",
    rheology: str = REFERENCE_RHEOLOGY,
) -> tuple[AlnaRecipe, LoadStudyRecipe]:
    """
    Selects the editable reference variation while retaining the existing pipeline policies.
    """

    producer = reference_recipe(
        alna_studies.read_recipe(alna_base.resolve()),
        WORKSPACE / "alna/solid_earth_model_profile_descriptions",
        scope,
        name,
        rheology,
    )
    template = read_recipe(load_template.resolve())

    if history_method is not None:

        template = replace(template, history_method=history_method)

    if grace_solution not in GRACE_SOLUTIONS:

        raise ValueError("Unknown GRACE solution.")
    reference = replace(REFERENCE_LOAD, product=GRACE_SOLUTIONS[grace_solution], mode=mode)
    recipe = build_sweep_recipes(template, scope, name, template.collection, reference=reference)[0]

    verify_inputs(recipe)
    return producer, recipe


def execute_reference(
    producer: AlnaRecipe,
    recipe: LoadStudyRecipe,
    request: ExecutionRequest,
    alna_root: Path,
    load_root: Path,
    save: bool,
    include_elastic: bool = False,
) -> None:
    """
    Executes certified producer and consumer stages, selecting only the rheology for diagnostics.
    """

    producer_root = prepare_revision(
        alna_root, {"recipe": wire(producer), "save_intermediates": save}, alna_runtime_identity()
    )
    atomic_json(producer_root / "reference-recipe.json", wire(producer))
    study = alna_studies.prepare_study(producer, producer_root)
    activate_revision(alna_root, producer_root)
    reference_ids = tuple(
        row.task_id for row in alna_studies.plan_study(producer).tasks if row.kind == "rheology"
    )
    status = frozen_alna.run_study(
        study, replace(request, batches=None, wait=True), reference_ids if save else ()
    )

    if status.state != "completed":

        raise ValueError("Reference ALNA collection is incomplete.")

    collection = replace(
        file_ref(producer_root / "collection.json", producer_root, "alna_collection"),
        path=str(producer_root / "collection.json"),
    )
    recipe = replace(recipe, collection=collection)

    if include_elastic:

        certified = load_studies.read_collection(producer_root / "collection.json")
        recipe = replace(recipe, target_ids=tuple(entry.task_id for entry in certified.entries))

    consumer_root = prepare_revision(
        load_root, {"recipe": wire(recipe), "save_intermediates": save}, runtime_identity()
    )
    print(json.dumps({"alna_revision": str(producer_root), "load_revision": str(consumer_root)}))
    atomic_json(consumer_root / "reference-recipe.json", wire(recipe))
    load_study = load_studies.prepare_study(recipe, consumer_root)
    activate_revision(load_root, consumer_root)
    status = frozen_load.run_studies(
        (load_study,), replace(request, wait=True), load_study.task_ids if save else ()
    )[0]

    if status.state != "completed":

        raise ValueError("Reference load study is incomplete.")


if __name__ == "__main__":

    raise SystemExit(main())
