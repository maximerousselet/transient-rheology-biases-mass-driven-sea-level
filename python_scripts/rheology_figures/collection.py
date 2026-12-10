"""
Regenerates a complete working manuscript collection from one study and one monthly reference.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from matplotlib.image import imread

from load_models.study_records import mapping, read_json
from load_models.workflow_revisions import current_revision
from manuscript_io import saved_result
from symbolic_base_models import output_directory, validate_output_directory

from .scope import AVAILABLE_COLLECTIONS, PRIVATE_GROUPS, PUBLIC_GROUPS
from .sweeps import scalar_study_roots


def collection_options(args: argparse.Namespace) -> argparse.Namespace:
    """
    Resolves named source locations; every task and reference association comes from saved records.
    """

    configuration = mapping(read_json(args.collection_config))
    common = output_directory("load_models").parents[2]
    locations = {"common_data": str(common), "transfer": str(common) + "_cluster_backup"}
    study = mapping(mapping(configuration["studies"])[args.study_name])
    reference = mapping(configuration["references"]).get(args.reference_model)
    args.alna_study = args.alna_study or Path(str(study["alna"]).format(**locations))
    args.sweeps = args.sweeps or [Path(str(study["sweeps"]).format(**locations))]
    args.study = args.study or (
        Path(str(mapping(reference)["study"]).format(**locations))
        if reference is not None
        else output_directory("load_models") / "studies" / args.reference_model
    )
    root = current_revision(args.study.resolve())
    args.study = root
    args.alna_study = current_revision(args.alna_study.resolve())
    args.sweeps = [current_revision(path.resolve()) for path in args.sweeps]
    records = {path.stem: mapping(read_json(path)) for path in (root / "tasks").glob("*.json")}
    elastic = [
        task
        for task, record in records.items()
        if record["target_id"] == record["elastic_reference_id"] and record["mode"] == "monthly"
    ]
    combined = [
        task
        for task, record in records.items()
        if record["target_id"] != record["elastic_reference_id"] and record["mode"] == "monthly"
    ]

    if len(elastic) != 1 or len(combined) != 1:

        raise ValueError("Named reference must contain exactly one monthly elastic/combined pair.")

    args.elastic_task, args.anelastic_task = elastic[0], combined[0]
    result, unused_attempt = saved_result(root, args.anelastic_task)
    model = result.spec.scientific.inputs.response.response.model.path
    args.reference_alna_study = next(
        parent for parent in model.parents if (parent / "collection.json").is_file()
    )
    args.response_task = str(records[args.anelastic_task]["target_id"])
    args.modulus_reference = args.response_task
    args.reference_product = [
        f"{family}={args.study}::{task}"
        for family, task in (("Elastic", args.elastic_task), ("Combined", args.anelastic_task))
    ]
    args.grace_source = Path(
        str(mapping(mapping(records[args.anelastic_task]["product"])["source"])["path"])
    )
    args.centre_source = [
        f"{name}={str(path).format(**locations)}"
        for name, path in mapping(configuration["centres"]).items()
    ]

    if args.collection == "full":

        args.budget_benchmark = (
            args.budget_benchmark
            or Path(__file__).resolve().parents[2]
            / "load_models/load_models/data/budget_residuals/benchmark.json"
        )

    return args


def lia_selection(studies: list[Path]) -> tuple[Path, str]:
    """
    Finds the unique mean-history LIA recipe; equivalent model tasks share that history input.
    """

    candidates: dict[str, tuple[Path, str]] = {}

    for root in scalar_study_roots(tuple(studies)):

        for path in sorted((root / "tasks").glob("*.json")):

            record = mapping(read_json(path))
            lia = mapping(record["lia"])

            if (
                lia["enabled"]
                and record["frederikse_canonical"] == "mean"
                and mapping(record["product"])["selector"] != "uniform_ddk5"
            ):

                candidates.setdefault(json.dumps(lia, sort_keys=True), (root, path.stem))

    if len(candidates) != 1:

        raise ValueError("Collection S2 requires one unique mean-history LIA recipe.")

    return next(iter(candidates.values()))


def publish_group(
    source: Path, destination: Path, metadata: str, substitutions: dict[str, str]
) -> None:
    """
    Replaces only generated working files and rewrites receipt paths to their persistent locations.
    """

    destination.mkdir(parents=True, exist_ok=True)

    for path in source.rglob("*"):

        if not path.is_file():

            continue

        target = destination / path.relative_to(source)

        if path.name == "inventory.json":

            target = destination / "metadata" / f"{metadata}.json"

        target.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix == ".json":

            content = path.read_text()

            for before, after in sorted(substitutions.items(), key=lambda item: -len(item[0])):

                content = content.replace(before, after)

            target.write_text(content)

        else:

            shutil.copy2(path, target)


def publish_figure_receipts(destination: Path, groups: tuple[tuple[str, ...], ...]) -> None:
    """
    Keeps each working figure's standard receipt current even when a producer exports a group.
    """

    for figures in groups:

        source = destination / "metadata" / ("-".join(figures).lower() + ".json")

        for number in figures:

            shutil.copy2(source, destination / "metadata" / f"figure_{number.lower()}.json")


def merge_collection_pdfs(staging: Path, groups: tuple[tuple[str, ...], ...]) -> Path:
    """
    Validates staged image formats and merges the manuscript PDFs in publication order.
    """

    for path in (staging / "figures").rglob("*.png"):

        imread(path)

    for path in (staging / "figures").rglob("*.pdf"):

        if not path.read_bytes().startswith(b"%PDF-"):

            raise ValueError("Rendered PDF is missing its format signature.")

    selected = {number for group in groups for number in group}
    order = ("1", "2", "3", "4", "4A", "4B", *(f"S{index}" for index in range(1, 12)))
    ordered_figures = tuple(number for number in order if number in selected)

    if "4" in selected:

        ordered_figures = tuple(number for number in ordered_figures if number not in ("4A", "4B"))
    pdfs = [
        next((staging / "figures").rglob(f"figure_{number.lower()}.pdf"))
        for number in ordered_figures
    ]
    merged = staging / "rheology_figures.pdf"
    subprocess.run(["pdfunite", *(str(path) for path in pdfs), str(merged)], check=True)
    return merged


def collection_groups(scope: str) -> tuple[tuple[str, ...], ...]:
    """
    Selects source groups without consulting private comparison inputs.
    """

    if scope not in AVAILABLE_COLLECTIONS:

        raise ValueError("The requested collection is unavailable in this source release.")

    return PUBLIC_GROUPS + PRIVATE_GROUPS if scope == "full" else PUBLIC_GROUPS


def collection_destination(scope: str) -> str:
    """
    Keeps full and public working products in distinct persistent directories.
    """

    return "rheology_manuscript/" + ("current" if scope == "full" else "public/current")


def export_collection(
    args: argparse.Namespace, dispatch: Callable[[argparse.Namespace, tuple[str, ...], Path], Path]
) -> Path:
    """
    Renders native manuscript groups and uniform-only S10 before publishing the collection.
    """

    collection_groups(args.collection)
    args = collection_options(args)
    relative_output = collection_destination(args.collection)
    destination = args.output or output_directory("load_models", kind="figures") / relative_output
    data_root = args.data_output or output_directory("load_models") / relative_output
    validate_output_directory(destination, "load_models", kind="figures")
    validate_output_directory(data_root, "load_models", kind="data")

    with tempfile.TemporaryDirectory(prefix="rheology-collection-") as temporary:

        staging = Path(temporary)

        for figures in collection_groups(args.collection):

            selected = argparse.Namespace(**vars(args))
            name = "-".join(figures).lower()
            selected.data_output = staging / "data" / name

            if figures == ("3",):

                selected.alna_study = args.reference_alna_study

            if figures == ("1",):

                selected.history_task = args.anelastic_task

            if figures == ("S2",):

                selected.study, selected.history_task = lia_selection(args.sweeps)

            print("Rendering " + ", ".join(figures), flush=True)
            dispatch(selected, figures, staging / "figures" / name)

        merged = merge_collection_pdfs(staging, collection_groups(args.collection))

        substitutions = {str(staging / "data"): str(data_root)}

        for path in (staging / "figures").iterdir():

            substitutions[str(path)] = str(destination)

        for path in (staging / "data").iterdir():

            library_root = (
                output_directory("alna") / relative_output if path.name == "3" else data_root
            )
            target = library_root / path.name
            substitutions[str(path)] = str(target)
            publish_group(path, target, path.name, substitutions)

        for path in (staging / "figures").iterdir():

            publish_group(path, destination, path.name, substitutions)

        shutil.copy2(merged, destination / merged.name)

    publish_figure_receipts(destination, collection_groups(args.collection))
    (destination / "collection.json").write_text(
        json.dumps(
            {
                "collection": args.collection,
                "omitted": [] if args.collection == "full" else ["4", "4C", "4D", "S11"],
                "study": args.study_name,
                "reference_model": args.reference_model,
                "reference_study": str(args.study),
                "elastic_task": args.elastic_task,
                "anelastic_task": args.anelastic_task,
                "alna_study": str(args.alna_study),
                "groups": collection_groups(args.collection),
                "S10": "Figure 4B format; uniform_ddk5 samples only",
            },
            indent=2,
        )
        + "\n"
    )
    return destination
