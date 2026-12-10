"""
Composes manuscript scalar panels from explicitly selected frozen study subsets.
"""

import json
from pathlib import Path

import numpy as np
import xarray as xr

from load_models.inputs import verify_source
from load_models.manuscript_products import (
    completed_product,
    conditional_spread,
    mean_domain,
    rheology_family,
    scalar_ensemble,
    scalar_stage_trends,
    select_manuscript_solutions,
    write_manuscript_dataset,
)
from load_models.study_records import mapping, read_json
from load_models.workflow_revisions import current_revision
from manuscript_io import export_figure
from scientific_figures.rheology import (
    FAMILY_COLORS,
    FIGURE_FOUR_TITLES,
    plot_conditional_sensitivity,
    plot_processing_distributions,
    plot_rheology_distributions,
)

from . import finish_export


def explicit_references(
    selections: list[str], domain: tuple[str, float] | None = None, uniform: bool = False
) -> dict[str, np.ndarray]:
    """
    Reads FAMILY=STUDY::TASK selections and checks their saved physical component flags.
    """

    references = {}

    for selection in selections:

        family, source = selection.split("=", 1)
        study, task = source.rsplit("::", 1)
        root = current_revision(Path(study).resolve())
        record = mapping(read_json(root / "tasks" / f"{task}.json"))

        if (mapping(record["product"])["selector"] == "uniform_ddk5") != uniform:

            continue

        if family not in FAMILY_COLORS or family in references:

            raise ValueError("Reference families must be known and unique.")

        result, unused_attempt = completed_product(root, task)

        if domain is not None and mean_domain(result) != domain:

            raise ValueError("Reference stars require the ensemble's actual buffered-ocean domain.")

        verify_source(result.spec.scientific.inputs.response.response.model)
        model = mapping(read_json(result.spec.scientific.inputs.response.response.model.path))
        flags = mapping(
            mapping(mapping(model["solid_earth_parameters"])["model"])["component_parameters"]
        )

        if rheology_family({"components": flags}) != family:

            raise ValueError("Reference family differs from its saved physical component flags.")

        references[family] = scalar_stage_trends(result)

    return references


def scalar_study_roots(selections: tuple[Path, ...]) -> tuple[Path, ...]:
    """
    Discovers direct child study records in selected revisions, never consulting figure inventories.
    """

    roots = []

    for selection in selections:

        root = current_revision(selection.resolve())
        candidates = (
            [root]
            if (root / "study.json").is_file()
            else sorted(path.parent for path in root.glob("*/study.json"))
        )

        if not candidates:

            raise ValueError(f"No scalar study records found in {root}.")

        roots.extend(candidates)

    if len(roots) != len(set(roots)):

        raise ValueError("Scalar study selections overlap.")

    return tuple(roots)


def figure_four_samples(ensemble: xr.Dataset) -> xr.Dataset:
    """
    Retains mean-history, no-LIA elastic controls and every nonelastic scientific cell.
    """

    return ensemble.where(
        (ensemble.family != "Elastic") | ((ensemble.history == "mean") & (ensemble.lia == "False")),
        drop=True,
    )


def export_figure_four_extrema(display: xr.Dataset, destination: Path) -> None:
    """
    Saves the displayed elastic and combined trend extrema in mm/yr beside Figure 4.
    """

    trends = display.trend.sel(stage="after_leakage_correction_load")
    extrema = {}

    for family in ("Elastic", "Combined"):

        values = trends.where(display.family == family, drop=True)
        extrema[family] = {"min": float(values.min()), "max": float(values.max())}

    (destination / "figure_4_trend_extrema_mm_per_year.json").write_text(
        json.dumps(extrema, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sensitivity_inputs(ensemble: xr.Dataset) -> dict[str, dict[str, np.ndarray]]:
    """
    Labels pinned axes and retains every conditional spread, including exact zeros.
    """

    labels = {
        "product": "GRACE/-FO\nsolution",
        "history": "historical barystatic\nsea level",
        "lia": "Extension to\nLittle Ice Age",
        "profile:attenuation": "Attenuation\nprofile",
        "profile:viscous": "long-term\nviscosity profile",
        r"\eta_m^{MANTLE-ASTHENOSPHERE_0}": "non-cratonic\nasthenospheric\nviscosity",
        r"\mu_r": "Relaxed shear\nmodulus ratio",
        r"\Delta^{ASTHENOSPHERE_0}": "Relaxed shear\nmodulus ratio\n(asthenosphere)",
    }
    joint_axes = (r"\alpha^{ASTHENOSPHERE_0}", r"\Delta^{ASTHENOSPHERE_0}")

    if all(name in ensemble.coords for name in joint_axes):

        pairs = [
            f"{alpha}|{delta}"
            for alpha, delta in zip(
                ensemble[joint_axes[0]].values, ensemble[joint_axes[1]].values, strict=True
            )
        ]
        ensemble = ensemble.drop_vars(list(joint_axes)).assign_coords(
            asthenosphere_transient=("sample", pairs)
        )
        labels["asthenosphere_transient"] = "Asthenosphere transient\nproperties (α, Δ)"

    spreads = {}

    for family in FAMILY_COLORS:

        selected = ensemble.where(ensemble.family == family, drop=True)
        spreads[family] = {}

        for name in ensemble.coords:

            if name in ("sample", "stage", "family") or len(set(selected[name].values)) < 2:

                continue

            label = labels.get(
                str(name),
                str(name)
                .replace(r"\alpha", "α")
                .replace(r"\Delta", "Δ")
                .replace("^{ASTHENOSPHERE_0}", " (asthenosphere)")
                .replace("^{NON-ASTH-MANTLE_0}", " (mantle)"),
            )
            values = conditional_spread(selected, str(name))
            spreads[family][label] = values

    return spreads


def figure_four_audit(ensemble: xr.Dataset) -> dict[str, object]:
    """
    Records actual display counts and sensitivity samples separately from source completion counts.
    """

    spreads = sensitivity_inputs(ensemble)
    return {
        "family_sample_counts": {
            family: int(
                np.isfinite(
                    ensemble.trend.sel(stage="after_leakage_correction_load").where(
                        ensemble.family == family, drop=True
                    )
                ).sum()
            )
            for family in FAMILY_COLORS
        },
        "conditional_spreads_mm_per_year": {
            family: {label: values.tolist() for label, values in group.items()}
            for family, group in spreads.items()
        },
        "elastic_selection": "Mean history, LIA disabled; no substitute controls.",
        "zero_spreads": "Retained in the sensitivity display and source numeric exports.",
        "conditional_standard_deviation_ddof": 0,
        "asthenosphere_transient": "Joint population spread over saved (alpha, Delta) pairs; "
        "all other axes fixed; equal weight per pair.",
        "axis_order": "Decreasing combined-family maximum; alphabetic ties/unavailable fallback.",
    }


def export_sweeps(
    studies: tuple[Path, ...],
    producer: Path,
    figures: tuple[str, ...],
    destination: Path,
    data_destination: Path,
    reference_products: list[str],
) -> Path:
    """
    Keeps missing cells explicit and exports scalar data alongside the reviewed-color figures.
    """

    roots = scalar_study_roots(studies)
    uniform = figures == ("S10",)
    ensemble = select_manuscript_solutions(
        scalar_ensemble(roots, current_revision(producer.resolve())), uniform=uniform
    )
    references = explicit_references(
        reference_products,
        (str(ensemble.attrs["ocean_mask_sha256"]), float(ensemble.attrs["ocean_area_m2"])),
    )
    destination.mkdir(parents=True, exist_ok=False)
    data_destination.mkdir(parents=True, exist_ok=False)
    write_manuscript_dataset(ensemble, data_destination / "scalar-ensemble.nc")
    display = figure_four_samples(ensemble)
    inventory = {}

    if "4B" in figures:

        export_figure_four_extrema(display, destination)

    for number in figures:

        if number == "4A":

            spreads = sensitivity_inputs(display)
            figure = plot_conditional_sensitivity(spreads, FIGURE_FOUR_TITLES["4A"])

        elif number in ("4B", "S10"):

            figure = plot_rheology_distributions(
                display,
                (
                    "S10. Rheology distributions — uniform continental load"
                    if uniform
                    else FIGURE_FOUR_TITLES["4B"]
                ),
                references,
            )

        else:

            figure = plot_processing_distributions(
                display, "Successive processing of 2003–2022 ocean mass trends", references
            )

        inventory[number] = export_figure(figure, destination / f"figure_{number.lower()}")

    return finish_export(
        destination,
        {
            "figures": inventory,
            "sources": ensemble.attrs,
            "figure_four_display": figure_four_audit(display),
            "scalar_data": str(data_destination / "scalar-ensemble.nc"),
            "reference_products": reference_products,
            "status": "Subset preparation; stars show only explicitly supplied reference products.",
            "conditional_standard_deviation_ddof": 0,
            "conditional_groups": "All other pinned axes fixed; absent cells excluded.",
        },
    )
