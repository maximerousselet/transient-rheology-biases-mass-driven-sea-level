"""
Composes raw Love-number envelopes and load-factor manuscript panels from certified ALNA tables.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from alna.tidal_constraints import constraint_file, read_constraints
from load_models.response_io import load_response
from load_models.study_collection import read_collection
from load_models.study_records import mapping, read_json
from load_models.workflow_revisions import current_revision
from manuscript_io import export_figure
from scientific_figures.rheology import plot_love_envelope, plot_manuscript_load_factor
from scientific_figures.tidal_comparison import tidal_k2

from . import finish_export
from .selection import batch_corners, corner_coordinates
from .tidal_comparison import default_comparison, integrated_comparison


def verify_comparison_q(comparison: xr.Dataset, selections: tuple[tuple[Path, str], ...]) -> None:
    """
    Requires the integrated green comparison to match the selected reference curve's Q profile.
    """

    root, task = selections[0]
    profiles = mapping(mapping(read_json(root / "tasks" / f"{task}.json"))["profiles"])

    if (
        mapping(profiles["attenuation"])["sha256"]
        != comparison.attrs["comparison_q_profile_sha256"]
    ):

        raise ValueError(
            "The integrated comparison must use the selected reference curve's Q profile."
        )

    comparison.attrs["comparison_q_matched_tasks"] = task


def export_responses(
    producer: Path,
    reference: str,
    figures: tuple[str, ...],
    destination: Path,
    reference_producer: Path | None = None,
    corner_tasks: tuple[str, ...] = (),
    tidal_model: str = "alna",
    tidal_recipe: Path | None = None,
) -> Path:
    """
    Selects a named physical reference and verifies the whole declared envelope collection.
    """

    if tidal_model not in ("alna", "simplified"):

        raise ValueError("tidal model must be alna or simplified.")

    root = current_revision(producer.resolve())
    collection = read_collection(root / "collection.json")
    reference_root = current_revision((reference_producer or producer).resolve())
    selected = load_response(
        read_collection(reference_root / "collection.json").selection(reference)
    )

    if corner_tasks and len(set(corner_tasks)) != 2:

        raise ValueError("S3 requires exactly two distinct explicit corner tasks.")

    envelope_tasks = corner_tasks or (batch_corners(root, collection) if "S3" in figures else ())

    if destination.exists():

        raise FileExistsError(f"Figure destination already exists: {destination}.")

    comparison = None

    if "S3" in figures and tidal_model == "alna":

        comparison = (
            default_comparison() if tidal_recipe is None else integrated_comparison(tidal_recipe)
        )
        verify_comparison_q(comparison, ((reference_root, reference),))

    if "S3" in figures:

        comparison = with_integrated_constraints(comparison)

    destination.mkdir(parents=True, exist_ok=False)
    inventory = {
        number: export_figure(
            (
                plot_manuscript_load_factor(selected, (2, 5, 10, 20))
                if number == "S9"
                else plot_love_envelope(
                    [load_response(collection.selection(task)) for task in envelope_tasks],
                    selected,
                    comparison,
                )
            ),
            destination / f"figure_{number.lower()}",
        )
        for number in figures
    }

    return finish_export(
        destination,
        {
            "reference": reference,
            "source": str(root),
            "figures": inventory,
            "collection_sha256": collection.collection.sha256,
            "reference_source": str(reference_root),
            "ensemble": list(envelope_tasks),
            "envelope_kind": "Opposite physical parameter corners; not all-model extrema",
            "corner_coordinate_order": [
                "alpha_asthenosphere",
                "alpha_mantle",
                "relaxed_modulus_ratio_asthenosphere",
                "maxwell_viscosity_asthenosphere_Pa_s",
            ],
            "period_display": (
                "S3: ensemble 0.01–100 yr; comparison native support within the 0.01–100 yr axis"
            ),
            "corner_coordinates": {
                task: corner_coordinates(
                    mapping(read_json(collection.selection(task).response.model.path))
                )
                for task in envelope_tasks
            },
            "normalization": "Each response divided by its matching elastic k2 or k2-prime",
            "literature": {
                "mode": tidal_model,
                "integration": dict(comparison.attrs) if comparison is not None else None,
                "source": (
                    str(comparison.attrs["comparison_source"])
                    if comparison is not None
                    else "No tidal comparison requested"
                ),
                "observation_source": str(constraint_file()) if "S3" in figures else None,
                "model": (
                    "ALNA recipe-pinned Love-number integration"
                    if tidal_model == "alna"
                    else "Numerically integrated elastic-tangent approximation"
                ),
                "observation_conversion_elastic_k2": (
                    comparison.attrs["observation_elastic_k2"] if comparison is not None else None
                ),
                "curve_normalization": (
                    "Matched ALNA elastic k2" if comparison is not None else "No comparison"
                ),
                "estimates": "18.6 yr ocean-corrected; Mf/Mm Table 2-derived; source uncertainties",
            },
            "envelope_records": [str(root / "tasks" / f"{task}.json") for task in envelope_tasks],
            "phase_units": "years, -arg(factor) * period / (2*pi); logarithmic y-axis",
        },
    )


def with_integrated_constraints(comparison: xr.Dataset | None) -> xr.Dataset:
    """
    Attach verified integrated observations, using their numerical tangent for simplified curves.
    """

    table = read_constraints()

    if comparison is None:

        periods = np.geomspace(0.01, 100, 1000)
        values = tidal_k2(periods, elastic_k2=table.elastic_k2, sensitivity=table.sensitivity)
        comparison = xr.Dataset(
            {
                "response": (("sample", "boundary", "component"), values[:, None, None]),
                "elastic": (
                    ("elastic_degree", "boundary", "component"),
                    np.asarray([[[table.elastic_k2]]]),
                ),
            },
            coords={
                "degree": ("sample", np.full(periods.size, 2)),
                "period_years": ("sample", periods),
                "elastic_degree": [2],
                "boundary": ["potential"],
                "component": ["k"],
            },
            attrs={
                "comparison_source": str(constraint_file()),
                "comparison_method": "Integrated elastic tangent, alpha=0.26",
            },
        )

    by_label = {row.period_label: row for row in table.constraints}
    comparison.attrs["tidal_observations"] = [
        [row.period_years, row.real, row.imag, row.sigma_real, row.sigma_imag]
        for row in (by_label[label] for label in ("18.6-year", "Mf", "Mm"))
    ]
    comparison.attrs["observation_elastic_k2"] = table.elastic_k2
    comparison.attrs["constraint_source"] = str(constraint_file())
    return comparison
