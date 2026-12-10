"""
Composes rheology manuscript figures from saved products and explicit physical diagnostics.
"""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import xarray as xr
from matplotlib.figure import Figure

from load_models.contracts import CompactRunResult
from load_models.figure_products import (
    buffered_ocean,
    degree_one_trend,
    load_comparison_audit,
    map_trends,
    paired_results,
)
from load_models.manuscript_products import require_native_task
from load_models.workflow_revisions import current_revision
from manuscript_io import export_figure, residual_panels, saved_result
from scientific_figures.load_signals import (
    LoadMapContext,
    plot_degree_one_panels,
    plot_fingerprint_panels,
    plot_load_panels,
)
from symbolic_base_models import output_directory, validate_output_directory

from .collection import export_collection
from .constraints import export_centres, export_constraints
from .private_figures import export_budgets, export_main_result
from .profiles import export_profiles
from .responses import export_responses
from .scope import AVAILABLE_COLLECTIONS, FULL_FIGURES, PUBLIC_FIGURES
from .sweeps import export_sweeps

FIGURES = FULL_FIGURES if "full" in AVAILABLE_COLLECTIONS else PUBLIC_FIGURES


def degree_one_panels(models: dict[str, CompactRunResult]) -> list[tuple[str, xr.DataArray]]:
    """
    Displays the retained initial degree one and both solved fields with paired differences.
    """

    initial = degree_one_trend(models["Elastic"], "reestimation")
    elastic = degree_one_trend(models["Elastic"], "degree_one")
    anelastic = degree_one_trend(models["Anelastic"], "degree_one")
    panels = [
        ("Elastic: initial isolated degree one", initial),
        ("Elastic: isolated degree one", elastic),
        ("Anelastic: isolated degree one", anelastic),
        ("Elastic − initial: isolated degree one", elastic - initial),
        ("Anelastic − elastic: isolated degree one", anelastic - elastic),
    ]

    for unused_label, field in panels:

        field.attrs["units"] = "mm yr-1"

    return panels


def manuscript_panels(number: str, trends: dict[str, xr.Dataset]) -> list[tuple[str, xr.DataArray]]:
    """
    Orders fingerprint and leakage panels by manuscript rows, retaining upward-positive OBD.
    """

    names = ("geoid", "obd") if number == "S5" else ("degree_one", "leakage")
    panels = []

    for model in ("Elastic", "Anelastic", "Anelastic − elastic"):

        for name in names:

            field = (
                trends["Anelastic"][name] - trends["Elastic"][name]
                if model == "Anelastic − elastic"
                else trends[model][name]
            )
            field.attrs["units"] = "mm yr-1"
            panels.append((f"{model}: {name}", field))

    return panels


def export_maps(
    study: Path,
    elastic_task: str,
    anelastic_task: str,
    figures: tuple[str, ...],
    destination: Path,
) -> Path:
    """
    Requires an explicit verified reference pair and writes a fresh, provenance-bearing export.
    """

    root = current_revision(study.resolve())
    require_native_task(root, elastic_task)
    require_native_task(root, anelastic_task)
    elastic, elastic_attempt = saved_result(root, elastic_task)
    anelastic, anelastic_attempt = saved_result(root, anelastic_task)
    pairs = paired_results([elastic, anelastic])

    if len(pairs) != 1 or pairs[0][0] is not elastic or pairs[0][1] is not anelastic:

        raise ValueError("Select one elastic control followed by its matched anelastic reference.")

    if not elastic.payload.masks.ocean.identical(anelastic.payload.masks.ocean):

        raise ValueError("Reference products must share their native ocean mask.")

    models = {"Elastic": elastic, "Anelastic": anelastic}
    trends = {name: map_trends(result, result.payload) for name, result in models.items()}
    validate_output_directory(destination, "load_models", kind="figures")
    destination.mkdir(parents=True, exist_ok=False)
    inventory = export_panels(models, trends, figures, destination)

    audit = {
        "source_revision": str(root),
        "elastic_task": elastic_task,
        "anelastic_task": anelastic_task,
        "attempts": [str(elastic_attempt), str(anelastic_attempt)],
        "figures": inventory,
        "corrections": load_comparison_audit(models, trends),
        "status": "Rendered from verified saved reference products; visual review required.",
        "ocean_buffer_km": 300,
        "display": (
            "Native scientific means; display smoothing only; saved inversion masks for S5/S6."
        ),
    }
    (destination / "inventory.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return destination


def manuscript_map_titles(figure: Figure, number: str, panel_count: int) -> None:
    """
    Applies manuscript display labels after scientific masks and scales are resolved.
    """

    if number not in ("S5", "S6", "S7"):

        return

    subject = "fingerprint components" if number == "S5" else "residuals"
    title = "leakage correction" if number == "S7" else f"Degree 1 inversion {subject}"
    figure.suptitle(title, fontsize=12, fontweight="bold")

    if number == "S7":

        figure.set_size_inches(12, 9)
        figure.set_layout_engine("compressed", rect=(0, 0, 1, 0.95), hspace=0.01, wspace=0.28)

    for index, axis in enumerate(figure.axes[:panel_count], 1):

        title = axis.get_title(loc="left")

        if number == "S5":

            label, separator, mean = title.partition("\n")
            label = ("C. - A.", "D. - E.")[index - 5] if index > 4 else label
            title = f"{chr(64 + index)}. {label}{separator}{mean}"

        elif number == "S6":

            title = f"{chr(64 + index)}. " + title.replace(
                "DDK2 residual", "DDK2 filtered residuals"
            )

        else:

            title = f"{chr(64 + index)}. " + title.replace("degree_one", "before").replace(
                "leakage", "after"
            )
        axis.set_title(title, fontsize=10, loc="left", fontweight="bold")

    if number == "S7":

        figure.canvas.draw()

        for colorbar_axis, panels, label in zip(
            figure.axes[panel_count:],
            (figure.axes[:4], figure.axes[4:6]),
            ("A–D: 2003–2022 trend (mm/yr)", "E–F: trend difference (mm/yr)"),
            strict=True,
        ):

            colorbar_axis.set_ylabel(label, fontsize=9)
            center = (panels[0].get_position().y1 + panels[-1].get_position().y0) / 2
            height = (panels[0].get_position().y1 - panels[-1].get_position().y0) * 0.85
            middle = (panels[0].get_position().x1 + panels[1].get_position().x0) / 2
            colorbar_axis.set_position((middle - 0.007, center - height / 2, 0.014, height))

    if number == "S6":

        figure.axes[-1].set_position((0.1, 0.06, 0.8, 0.032))
        figure.axes[-1].set_xlabel("2003–2022 inversion residual trend (mm/yr)")


def export_panels(
    models: dict[str, CompactRunResult],
    trends: dict[str, xr.Dataset],
    figures: tuple[str, ...],
    destination: Path,
) -> dict[str, list[str]]:
    """
    Composes the selected layouts using producer masks and the existing map renderer.
    """

    anelastic = models["Anelastic"]
    masks = anelastic.payload.masks
    ocean = masks.get("ocean_buffered", buffered_ocean(anelastic, masks.ocean, 300))
    context = LoadMapContext(ocean, masks.area, ocean)
    inventory = {}

    for number in figures:

        if number == "S4":

            panels = degree_one_panels(models)

        elif number == "S6":

            panels = residual_panels(models, destination)

        else:

            panels = manuscript_panels(number, trends)
        figure_context = (
            LoadMapContext(
                ocean,
                masks.area,
                ocean,
                inversion_masks={
                    name: result.payload.masks.degree_one for name, result in models.items()
                },
            )
            if number in ("S4", "S5", "S6")
            else context
        )

        if number == "S4":

            figure = plot_degree_one_panels(panels, figure_context)

        elif number == "S5":

            figure = plot_fingerprint_panels(panels, figure_context)

        else:

            figure = plot_load_panels(
                panels, 2 if number == "S6" else 3, figure_context, f"Figure {number}"
            )

        manuscript_map_titles(figure, number, len(panels))
        inventory[number] = export_figure(figure, destination / f"figure_{number.lower()}")

    return inventory


def require_options(args: argparse.Namespace, names: tuple[str, ...]) -> None:
    """
    Reports missing scientific selections before opening an output directory.
    """

    missing = ["--" + name.replace("_", "-") for name in names if not getattr(args, name)]

    if missing:

        raise ValueError("This figure group requires " + ", ".join(missing) + ".")


def dispatch(args: argparse.Namespace, figures: tuple[str, ...], destination: Path) -> Path:
    """
    Keeps independent source selections explicit and rejects mixed figure groups.
    """

    if not set(figures).issubset(FIGURES):

        raise ValueError("The selected panels are outside this source release's figure scope.")

    groups = {
        "main": ("4",),
        "centres": ("S1",),
        "constraints": ("1", "S2"),
        "profiles": ("2", "3"),
        "responses": ("S3", "S9"),
        "sweeps": ("4A", "4B", "S8"),
        "uniform": ("S10",),
        "budgets": ("4C", "4D", "S11"),
        "maps": ("S4", "S5", "S6", "S7"),
    }
    selected = [name for name, numbers in groups.items() if set(figures).issubset(numbers)]

    if len(selected) != 1:

        raise ValueError("Select one figure source group per invocation.")

    data_library = "alna" if selected[0] == "profiles" else "load_models"
    data_destination = args.data_output or (
        output_directory(data_library, kind="data") / "rheology_manuscript" / uuid4().hex
    )
    validate_output_directory(data_destination, data_library, kind="data")

    match selected[0]:

        case "main":

            require_options(
                args,
                (
                    "study",
                    "elastic_task",
                    "anelastic_task",
                    "sweeps",
                    "alna_study",
                    "budget_benchmark",
                ),
            )
            result = export_main_result(args, destination, data_destination)

        case "centres":

            require_options(args, ("centre_source",))
            result = export_centres(args.centre_source, destination)

        case "constraints":

            require_options(args, ("study", "history_task"))

            if len(figures) != 1:

                raise ValueError("Select one temporal constraint figure per invocation.")

            result = export_constraints(
                figures[0], args.study, args.history_task, args.grace_source, destination
            )

        case "profiles":

            require_options(args, ("alna_study",))
            result = export_profiles(
                args.alna_study,
                tuple(args.model_tasks or ()),
                figures,
                destination,
                data_destination,
                args.modulus_reference,
            )

        case "responses":

            require_options(args, ("alna_study", "response_task"))
            result = export_responses(
                args.alna_study,
                args.response_task,
                figures,
                destination,
                args.reference_alna_study,
                tuple(args.corner_tasks or ()),
                args.tidal_model,
                args.tidal_recipe,
            )

        case "sweeps" | "uniform":

            require_options(args, ("sweeps", "alna_study"))
            result = export_sweeps(
                tuple(args.sweeps),
                args.alna_study,
                figures,
                destination,
                data_destination,
                args.reference_product,
            )

        case "budgets":

            require_options(args, ("study", "elastic_task", "anelastic_task"))
            result = export_budgets(
                args.study,
                args.elastic_task,
                args.anelastic_task,
                figures,
                destination,
                args.budget_benchmark,
                data_destination,
            )

        case _:

            require_options(args, ("study", "elastic_task", "anelastic_task"))
            result = export_maps(
                args.study, args.elastic_task, args.anelastic_task, figures, destination
            )
    return result


def main() -> None:
    """
    Accepts explicit producer task IDs; never guesses the manuscript reference from task ordering.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", choices=AVAILABLE_COLLECTIONS)

    if "full" in AVAILABLE_COLLECTIONS:

        parser.add_argument(
            "--all",
            action="store_const",
            const="full",
            dest="collection",
            help="Regenerate the complete private manuscript collection.",
        )
    parser.add_argument("--study-name", default="intermediate")
    parser.add_argument("--reference-model", default="reference")
    parser.add_argument(
        "--collection-config", type=Path, default=Path(__file__).with_name("collection.json")
    )
    parser.add_argument("--study", type=Path)
    parser.add_argument("--elastic-task")
    parser.add_argument("--anelastic-task")
    parser.add_argument(
        "--sweeps",
        nargs="+",
        type=Path,
        help="Scalar study directories or a parent revision containing study.json children.",
    )
    parser.add_argument("--alna-study", type=Path)
    parser.add_argument("--reference-alna-study", type=Path)
    parser.add_argument("--response-task")
    parser.add_argument("--corner-tasks", nargs=2)
    parser.add_argument(
        "--tidal-model",
        choices=("alna", "simplified"),
        default="alna",
        help="S3 curve: full ALNA integration (default) or integrated elastic tangent.",
    )
    parser.add_argument(
        "--tidal-recipe",
        type=Path,
        help="Explicit single-rheology ALNA study recipe for the S3 comparison.",
    )
    parser.add_argument("--model-tasks", nargs="+")
    parser.add_argument("--modulus-reference")
    parser.add_argument("--data-output", type=Path)
    parser.add_argument("--history-task")
    parser.add_argument("--grace-source", type=Path)
    parser.add_argument("--centre-source", action="append", default=[])

    if "full" in AVAILABLE_COLLECTIONS:

        parser.add_argument("--budget-benchmark", type=Path)

    else:

        parser.set_defaults(budget_benchmark=None)
    parser.add_argument("--reference-product", action="append", default=[])
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=["S5", "S6", "S7"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.collection:

        print(export_collection(args, dispatch))
        return

    destination = args.output or (
        output_directory("load_models", kind="figures") / "rheology_manuscript" / uuid4().hex
    )
    figures = tuple(dict.fromkeys(args.figures))
    validate_output_directory(destination, "load_models", kind="figures")

    print(dispatch(args, figures, destination))


if __name__ == "__main__":

    main()
