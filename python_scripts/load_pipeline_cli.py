"""
Defines and executes the complete ALNA-to-load study using public library APIs.
"""

import argparse
import importlib
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, get_args

from alna import frozen_studies as frozen_alna
from alna import studies as alna_studies
from alna.load_study_design import DEFAULT_USE_ADIMENSIONALIZATION_TAU_0
from alna.load_study_design import build_recipe as alna_recipe
from alna.load_study_design import reference_recipe
from alna.study_records import AlnaRecipe
from alna.study_records import runtime_identity as alna_runtime_identity
from load_models import frozen_studies as frozen_load
from load_models import studies as load_studies
from load_models.contracts import HistoryMethod
from load_models.locking import kernel_lock
from load_models.pipeline_design import (
    PRODUCT_SELECTIONS,
    ReferenceLoad,
    Scope,
    build_sweep_recipes,
    verify_inputs,
)
from load_models.products import runtime_identity
from load_models.response_products import ResponsePreparation
from load_models.study_execution import study_progress
from load_models.study_recipe import GRACE_SOLUTIONS, LoadStudyRecipe, decode_recipes
from load_models.study_recipe import read_recipe as load_recipe
from load_models.study_recipe import resolve_refs, valid_name
from load_models.study_records import (
    FileRef,
    atomic_json,
    decode,
    exact,
    file_ref,
    mapping,
    read_json,
    wire,
)
from load_models.study_reuse import reuse_intermediate
from load_models.verification import verification_scope
from load_models.workflow_inputs import (
    SourceLocations,
    prepare_template,
    selected_inventory,
    source_product_files,
)
from load_models.workflow_revisions import activate_revision, current_revision, prepare_revision
from load_models.workflow_validation import verify_reduced_pipeline
from reference_assumptions import REFERENCE_LOAD, REFERENCE_RHEOLOGY
from study_cli import execution_request, parser_for, prepare_export_policy
from symbolic_base_models import output_directory, validate_output_directory
from symbolic_base_models.execution import ExecutionRequest, workspace_python

WORKSPACE = Path(__file__).resolve().parents[1]
type Sweep = Literal["all", "rheology", "load"]

__all__ = ["main"]


def prepare_inputs(args: argparse.Namespace) -> None:
    """
    Rebuilds pinned input adapters from source-controlled definitions and retained mission files.
    """

    mission = output_directory("pygfotoolbox") / "GRACE(-FO)"
    module = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")
    selected = args.data_root or os.environ.get("GRACE_PIPELINE_DATA_ROOT")
    selectors = (
        (GRACE_SOLUTIONS[args.grace_solution],)
        if args.grace_solution is not None
        else PRODUCT_SELECTIONS[args.scope]
    )
    products = source_product_files(selectors)

    if args.grace_stage == "ddk5":

        products = tuple(name for name in products if name != "ENSEMBLE_MSSA.nc")

    if not products:

        raise ValueError("Selected GRACE solutions require MSSA; use --grace-stage both.")

    branches = (
        *(("ddk5",) if any(name.endswith("_DDK5.nc") for name in products) else ()),
        *(("mssa",) if "ENSEMBLE_MSSA.nc" in products else ()),
    )
    locations = SourceLocations(
        selected_inventory(
            mission,
            Path(selected) if selected else None,
            branches,
        ),
        mission,
        Path(module.apply_ddk_filter_dir),
        WORKSPACE / "load_models/examples/coarse_study.json",
        products,
    )
    root = args.output_root or (output_directory("load_models") / "workflow_inputs" / args.scope)
    validate_output_directory(root, "load_models")
    print(prepare_template(root, locations, native=args.scope != "test"))


def design(args: argparse.Namespace) -> None:
    """
    Writes portable, pinned input recipes without integration, reconstruction or submission.
    """

    valid_name(args.name)
    base = alna_studies.read_recipe(args.alna_base.resolve())
    template = load_recipe(args.load_template.resolve())

    if args.history_method is not None:

        template = replace(template, history_method=args.history_method)

    profiles = WORKSPACE / "alna/solid_earth_model_profile_descriptions"
    producer = (
        reference_recipe(
            base,
            profiles,
            args.scope,
            args.name,
            REFERENCE_RHEOLOGY,
            bool(args.use_adimensionalization_tau_0),
            args.uniform_use_adimensionalization_tau_0,
            args.two_layer_use_adimensionalization_tau_0,
        )
        if args.sweep == "load"
        else alna_recipe(
            base,
            profiles,
            args.scope,
            args.name,
            bool(args.use_adimensionalization_tau_0),
            args.uniform_use_adimensionalization_tau_0,
            args.two_layer_use_adimensionalization_tau_0,
        )
    )

    reference = REFERENCE_LOAD if args.sweep == "rheology" else None
    recipes = build_sweep_recipes(
        template, args.scope, args.name, template.collection, reference=reference
    )

    for recipe in recipes:

        verify_inputs(recipe)
    directory = args.config_dir.resolve()
    definition = {
        "scope": args.scope,
        "name": args.name,
        "sweep": args.sweep,
        "reference_load": wire(reference) if reference is not None else None,
        "producer": asdict(producer),
        "template": wire(template),
        "recipes": [wire(recipe) for recipe in recipes],
    }
    revision = prepare_revision(directory, definition, {})
    atomic_json(revision / "alna.json", asdict(producer))
    atomic_json(revision / "load-template.json", wire(template))
    # Entry points can change; references used by a running pipeline stay pinned to a snapshot.
    atomic_json(directory / "alna.json", asdict(producer), replace=True)
    atomic_json(directory / "load-template.json", wire(template), replace=True)
    atomic_json(
        directory / "pipeline.json",
        {
            "schema": "load.pipeline/v3",
            "recipes": [wire(recipe) for recipe in recipes],
            "scope": args.scope,
            "name": args.name,
            "sweep": args.sweep,
            "reference_load": wire(reference) if reference is not None else None,
            "alna": wire(file_ref(revision / "alna.json", directory, "alna_recipe")),
            "load": wire(file_ref(revision / "load-template.json", directory, "load_recipe")),
        },
        replace=True,
    )
    activate_revision(directory, revision)
    print(
        json.dumps(
            {
                "pipeline": str(directory / "pipeline.json"),
                "rheologies": len(producer.rheologies),
                "hypotheses": len(producer.rheologies)
                + (0 if args.sweep == "load" else len(producer.elastic_references)),
                "producer_tasks": len(producer.rheologies) + len(producer.elastic_references),
                "sweep": args.sweep,
                "load_tasks": task_count(producer, recipes, args.sweep),
            }
        )
    )


@dataclass(frozen=True)
class Pipeline:
    """
    Holds a pinned sweep selection independently of later edits to reference defaults.
    """

    scope: Scope
    name: str
    sweep: Sweep
    producer: AlnaRecipe
    template: LoadStudyRecipe
    reference_load: ReferenceLoad | None
    recipes: tuple[LoadStudyRecipe, ...] | None = None


def read_pipeline(config: Path, sweep: Sweep, *, verify_sources: bool = True) -> Pipeline:
    """
    Checks versioned configuration and refuses execution through a different sweep script.
    """

    content = read_json(config)
    legacy = isinstance(content, dict) and content.get("schema") == "load.pipeline/v1"
    pinned = isinstance(content, dict) and content.get("schema") == "load.pipeline/v3"
    record = exact(
        content,
        (
            "schema scope name alna load"
            if legacy
            else "schema scope name sweep reference_load alna load" + (" recipes" if pinned else "")
        ),
    )

    if record["schema"] not in (
        "load.pipeline/v1",
        "load.pipeline/v2",
        "load.pipeline/v3",
    ) or record["scope"] not in (
        "test",
        "intermediate",
        "full",
    ):

        raise ValueError("Unsupported pipeline schema or scope.")

    selected_sweep = "all" if legacy else record["sweep"]

    if selected_sweep != sweep:

        raise ValueError("Pipeline configuration belongs to a different sweep script.")

    reference = (
        None
        if legacy or record["reference_load"] is None
        else decode(ReferenceLoad, record["reference_load"])
    )

    if (sweep == "rheology") != (reference is not None):

        raise ValueError("Only rheology sweeps require fixed load assumptions.")

    scope: Scope = (
        "test"
        if record["scope"] == "test"
        else "intermediate" if record["scope"] == "intermediate" else "full"
    )
    name = str(record["name"])
    valid_name(name)
    producer = alna_studies.read_recipe(
        decode(FileRef, record["alna"]).source(config.parent).path,
        verify_sources=verify_sources,
    )
    template = load_recipe(decode(FileRef, record["load"]).source(config.parent).path)
    recipes = decode_recipes(resolve_refs(record["recipes"], config.parent)) if pinned else None

    return Pipeline(scope, name, sweep, producer, template, reference, recipes)


def run(args: argparse.Namespace) -> None:
    """
    Waits for certified producer completion before executing every selected load combination.
    """

    config = args.config.resolve()
    pipeline = read_pipeline(config, args.sweep)

    if getattr(args, "reuse_intermediate", None) is not None and (
        pipeline.scope != "full" or not args.ocean_mean_trends_only
    ):

        raise ValueError("Intermediate reuse requires a full scalar-export study.")

    if (
        getattr(args, "reuse_intermediate", None) is not None
        and not args.reuse_intermediate.is_dir()
    ):

        raise ValueError("Intermediate export path must be an existing directory.")
    controls = args.execution[1:] if args.execution[:1] == ["--"] else args.execution
    parsed = parser_for(load=True).parse_args(["run", "--config", str(config), *controls])
    workspace_python(WORKSPACE, parsed.venv)

    if parsed.output_root is not None:

        raise ValueError("Use --alna-root and --load-root before the execution separator.")

    if parsed.ocean_mean_trends_only is not None:

        raise ValueError("Set --ocean-mean-trends-only before the execution separator.")

    request = execution_request(parsed, load=True)
    alna_root = (
        args.alna_root.resolve()
        if args.alna_root
        else output_directory("alna", args.category)
        / "solid_earth_numerical_models"
        / pipeline.name
    )
    load_root = (
        args.load_root.resolve()
        if args.load_root
        else output_directory("load_models", args.category) / "studies" / pipeline.name
    )
    validate_output_directory(alna_root, "alna")
    validate_output_directory(load_root, "load_models")
    recipes = pipeline.recipes or build_sweep_recipes(
        pipeline.template,
        pipeline.scope,
        pipeline.name,
        pipeline.template.collection,
        reference=pipeline.reference_load,
    )
    count = task_count(pipeline.producer, recipes, pipeline.sweep)

    if args.verify_reduced and (
        pipeline.scope != "test" or pipeline.sweep != "all" or args.ocean_mean_trends_only
    ):

        raise ValueError("Reduced verification requires the complete coarse full-export study.")
    print(
        json.dumps({"alna_root": str(alna_root), "load_root": str(load_root), "load_tasks": count})
    )

    if request.dry_run:

        return

    with kernel_lock(load_root / "locks" / "coordinator.lock"):

        for recipe in recipes:

            verify_inputs(recipe)
        resume = getattr(args, "resume", False)

        if resume:

            verify_resume_runtime(load_root, runtime_identity())
        producer_root = execution_revision(
            alna_root, wire(pipeline.producer), alna_runtime_identity(), resume
        )
        producer_study = alna_studies.prepare_study(pipeline.producer, producer_root)
        activate_revision(alna_root, producer_root)
        status = frozen_alna.run_study(producer_study, replace(request, batches=None, wait=True))

        if status.state != "completed":

            raise ValueError("ALNA collection is incomplete; downstream execution is refused.")

        run_load_studies(
            recipes,
            pipeline.sweep,
            pipeline.scope,
            producer_root,
            load_root,
            request,
            count,
            ocean_mean_trends_only=args.ocean_mean_trends_only,
            resume=resume,
            reuse_exports=getattr(args, "reuse_intermediate", None),
        )

        if args.verify_reduced:

            verify_reduced_pipeline(load_root, pipeline.name)


@verification_scope()
def pipeline_status(args: argparse.Namespace) -> None:
    """
    Verifies saved load completions without preparing inputs or submitting workers.
    """

    pipeline = read_pipeline(args.config, args.sweep, verify_sources=not args.progress)
    root = (
        args.load_root or output_directory("load_models", args.category) / "studies" / pipeline.name
    )
    revision = current_revision(root)
    record = mapping(read_json(revision / "revision.json"))
    recipes = decode_recipes(mapping(record["configuration"])["recipes"])

    if args.progress:

        print(
            json.dumps(
                {
                    "load_revision": str(revision),
                    "assurance": (
                        "operational markers only; scientific content has not been verified"
                    ),
                    "studies": [study_progress(revision / recipe.study) for recipe in recipes],
                },
                indent=2,
            )
        )
        return

    summaries = []

    for recipe in recipes:

        status = load_studies.study_status(revision / recipe.study)
        completed = sum(task["state"] == "completed" for task in status.tasks)
        summaries.append(
            {
                "study": recipe.study,
                "total": len(status.tasks),
                "completed": completed,
                "unfinished": len(status.tasks) - completed,
            }
        )
    print(
        json.dumps(
            {
                "load_revision": str(revision),
                "studies": summaries,
                **{
                    key: sum(row[key] for row in summaries)
                    for key in ("total", "completed", "unfinished")
                },
            }
        )
    )


def run_load_studies(
    recipes: tuple[LoadStudyRecipe, ...],
    sweep: Sweep,
    scope: Scope,
    alna_root: Path,
    load_root: Path,
    request: ExecutionRequest,
    count: int,
    *,
    ocean_mean_trends_only: bool = False,
    resume: bool = False,
    reuse_exports: Path | None = None,
) -> None:
    """
    Resolves case-dependent LIA into ordinary load studies after certified producer completion.
    """

    collection = replace(
        file_ref(alna_root / "collection.json", alna_root, "alna_collection"),
        path=str(alna_root / "collection.json"),
    )
    target_ids = collection_targets(alna_root, sweep)
    recipes = tuple(
        replace(
            recipe,
            collection=collection,
            target_ids=target_ids,
        )
        for recipe in recipes
    )
    load_root = execution_revision(
        load_root,
        {
            "recipes": [wire(recipe) for recipe in recipes],
            "scope": scope,
            "sweep": sweep,
            **({"ocean_mean_trends_only": True} if ocean_mean_trends_only else {}),
        },
        runtime_identity(),
        resume,
    )
    print(json.dumps({"alna_revision": str(alna_root), "load_revision": str(load_root)}))
    activate_revision(load_root.parent.parent, load_root)
    studies = prepare_load_studies(recipes, load_root, ocean_mean_trends_only)

    if reuse_exports is not None:

        print(json.dumps({"intermediate_reuse": reuse_intermediate(studies, reuse_exports)}))
    statuses = frozen_load.run_studies(tuple(studies), replace(request, wait=True))

    if any(status.state != "completed" for status in statuses):

        raise ValueError("Load pipeline is incomplete.")
    summaries = [
        {"study": study.root.name, "task_count": len(study.task_ids), "state": "completed"}
        for study in studies
    ]

    if sum(int(row["task_count"]) for row in summaries) != count:

        raise ValueError("Completed load inventory differs from the complete pipeline design.")

    atomic_json(
        load_root / "pipeline-completion.json",
        {
            "schema": "load.pipeline.completion/v2",
            "scope": scope,
            "sweep": sweep,
            "load_tasks": count,
            "studies": summaries,
            **({"ocean_mean_trends_only": True} if ocean_mean_trends_only else {}),
        },
        replace=True,
    )


def prepare_load_studies(
    recipes: tuple[LoadStudyRecipe, ...], load_root: Path, ocean_mean_trends_only: bool
) -> tuple[load_studies.LoadStudy, ...]:
    """
    Prepares every selected study before workers begin consuming the shared response inputs.
    """

    studies = []
    responses = ResponsePreparation(load_root / "prepared_responses")

    with load_studies.preparation_session(load_root / "prepared_adapters") as resources:

        for recipe in recipes:

            atomic_json(load_root / "configuration" / f"{recipe.study}.json", wire(recipe))

            prepare_export_policy(load_root / recipe.study, ocean_mean_trends_only)
            study = load_studies.prepare_study(
                recipe, load_root / recipe.study, responses, resources=resources
            )

            studies.append(study)

    return tuple(studies)


def collection_targets(root: Path, sweep: Sweep) -> tuple[str, ...]:
    """
    Resolves certified target identities once before binding the saved recipes.
    """

    collection = load_studies.read_collection(root / "collection.json")
    return tuple(
        entry.task_id for entry in (collection.targets if sweep == "load" else collection.entries)
    )


def verify_resume_runtime(root: Path, runtime: object) -> None:
    """
    Rejects stale load runtime before submitting any upstream numerical work.
    """

    if (root / "current.json").exists() and mapping(
        read_json(current_revision(root) / "revision.json")
    )["runtime"] != runtime:

        raise ValueError("Saved runtime changed; resume refused. Use --regenerate deliberately.")


def execution_revision(root: Path, configuration: object, runtime: object, resume: bool) -> Path:
    """
    Refuses changed execution identities during an explicitly pinned resume.
    """

    if resume and (root / "current.json").exists():

        selected = current_revision(root)
        record = read_json(selected / "revision.json")

        if record != {
            "schema": "workflow.revision/v1",
            "configuration": configuration,
            "runtime": runtime,
        }:

            raise ValueError(
                "Saved execution configuration or runtime changed; resume refused. "
                "Use --regenerate deliberately to prepare a new execution revision."
            )
        return selected

    return prepare_revision(root, configuration, runtime)


def task_count(producer: AlnaRecipe, recipes: tuple[LoadStudyRecipe, ...], sweep: Sweep) -> int:
    """
    Counts the actual load axes, including the elastic target only in all-rheology sweeps.
    """

    hypotheses = len(producer.rheologies) + (
        0 if sweep == "load" else len(producer.elastic_references)
    )

    if sweep == "load" and len(producer.rheologies) != 1:

        raise ValueError("A fixed-rheology sweep requires exactly one selected rheology.")

    return hypotheses * sum(
        len(recipe.product_modes) * len(recipe.frederikse) * len(recipe.lia) for recipe in recipes
    )


def apply_tau_defaults(args: argparse.Namespace, uniform: bool, two_layer: bool) -> None:
    """
    Applies entry-point tau defaults without overriding explicitly selected group controls.
    """

    for group, default in (("uniform", uniform), ("two_layer", two_layer)):

        option = f"{group}_use_adimensionalization_tau_0"

        if getattr(args, option) is None:

            setattr(
                args,
                option,
                (
                    default
                    if args.use_adimensionalization_tau_0 is None
                    else args.use_adimensionalization_tau_0
                ),
            )


def configure_execution(execute: argparse.ArgumentParser) -> None:
    """
    Defines pipeline execution and archival reuse controls.
    """

    execute.add_argument("--config", type=Path, required=True)
    execute.add_argument("--resume", action="store_true")
    execute.add_argument("--reuse-intermediate", type=Path)
    execute.add_argument("--alna-root", type=Path)
    execute.add_argument("--load-root", type=Path)
    execute.add_argument("--verify-reduced", action="store_true")
    execute.add_argument(
        "--ocean-mean-trends-only",
        action="store_true",
        help="Retain only buffered-ocean trends for 1900-2002 and 2003-2022.",
    )
    execute.add_argument("--category", choices=("scripts", "scientific_tests"), default="scripts")
    execute.add_argument("execution", nargs=argparse.REMAINDER)


def main(
    sweep: Sweep = "all",
    uniform_use_adimensionalization_tau_0: bool = DEFAULT_USE_ADIMENSIONALIZATION_TAU_0,
    two_layer_use_adimensionalization_tau_0: bool = DEFAULT_USE_ADIMENSIONALIZATION_TAU_0,
) -> int:
    """
    Separates recipe definition from explicitly requested numerical execution.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(sweep=sweep)
    verbs = parser.add_subparsers(dest="verb", required=True)
    preparation = verbs.add_parser("prepare-inputs")
    preparation.add_argument("--scope", choices=("test", "intermediate", "full"), required=True)
    preparation.add_argument("--output-root", type=Path)
    preparation.add_argument("--data-root", type=Path, help="Require this registered raw snapshot.")
    preparation.add_argument("--grace-stage", choices=("ddk5", "both"), default="both")
    preparation.add_argument("--grace-solution", choices=tuple(GRACE_SOLUTIONS))
    verification = verbs.add_parser("verify-reduced")
    verification.add_argument("--load-root", type=Path, required=True)
    verification.add_argument("--name", required=True)
    definition = verbs.add_parser("design")
    definition.add_argument("--scope", choices=("test", "intermediate", "full"), required=True)
    definition.add_argument("--name", required=True)
    definition.add_argument(
        "--use-adimensionalization-tau-0",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set bounded-spectrum tau_0 for both groups unless a group flag overrides it.",
    )

    for group in ("uniform", "two-layer"):

        definition.add_argument(
            f"--{group}-use-adimensionalization-tau-0",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Override bounded-spectrum tau_0 for the {group} group.",
        )
    definition.add_argument(
        "--alna-base", type=Path, default=WORKSPACE / "alna/examples/coarse_study.json"
    )
    definition.add_argument("--load-template", type=Path, required=True)
    definition.add_argument(
        "--history-method",
        choices=get_args(HistoryMethod),
        help="Override the template's pointwise historical uncertainty method.",
    )
    definition.add_argument("--config-dir", type=Path, required=True)
    status = verbs.add_parser("status")
    status.add_argument("--config", type=Path, required=True)
    status.add_argument("--load-root", type=Path)
    status.add_argument(
        "--progress",
        action="store_true",
        help="Read operational markers without scientific verification.",
    )
    status.add_argument("--category", choices=("scripts", "scientific_tests"), default="scripts")
    execute = verbs.add_parser("run")
    configure_execution(execute)
    args = parser.parse_args()

    try:

        if args.verb == "prepare-inputs":

            prepare_inputs(args)

        elif args.verb == "verify-reduced":

            verify_reduced_pipeline(args.load_root, args.name)

        elif args.verb == "status":

            pipeline_status(args)

        elif args.verb == "design":

            apply_tau_defaults(
                args, uniform_use_adimensionalization_tau_0, two_layer_use_adimensionalization_tau_0
            )
            design(args)

        else:

            run(args)

    except (OSError, ValueError, RuntimeError) as error:

        print(str(error), file=sys.stderr)
        return 1

    return 0
