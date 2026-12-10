"""
Composes physical profiles and evaluates implemented modulus diagnostics from certified models.
"""

from pathlib import Path

import numpy as np

from alna import load_solid_earth_numerical_model
from alna.intermediates import physical_profiles, save_modulus_profiles
from load_models.manuscript_products import rheology_family
from load_models.study_collection import read_collection
from load_models.study_records import mapping, read_json
from load_models.workflow_revisions import current_revision
from manuscript_io import export_figure
from scientific_figures.modulus import ModulusLayer, read_modulus_layers
from scientific_figures.radial_profiles import PhysicalLayers, plot_radial_profiles
from scientific_figures.rheology import FAMILY_COLORS, plot_compliance_families

from . import finish_export


def reference_moduli(
    root: Path, task: str, destination: Path
) -> dict[str, tuple[ModulusLayer, ...]]:
    """
    Evaluates four component choices on the same certified reference physical profiles.
    """

    collection = read_collection(root / "collection.json")
    source = collection.selection(task).response.model.path
    result = {}

    for family, viscous, transient in (
        ("Elastic", False, False),
        ("Maxwell", True, False),
        ("Transient", False, True),
        ("Combined", True, True),
    ):

        model = load_solid_earth_numerical_model(
            source.stem, source.parent, force_transient=transient, force_viscous=viscous
        )
        directory = destination / family.lower()
        save_modulus_profiles(model, np.array([10.0, 100.0, 1000.0]), directory)
        result[family] = read_modulus_layers(directory)

    return result


def profile_inputs(
    root: Path, tasks: tuple[str, ...], figures: tuple[str, ...], data_destination: Path
) -> tuple[dict[str, PhysicalLayers], dict[str, tuple[ModulusLayer, ...]]]:
    """
    Evaluates certified physical models and retains derived modulus archives separately.
    """

    collection = read_collection(root / "collection.json")
    entries = {entry.task_id: entry for entry in collection.entries}
    profiles = {}
    moduli = {}
    profile_tasks = tuple(entries) if "2" in figures else tasks

    for task in profile_tasks:

        record = mapping(read_json(root / "tasks" / f"{task}.json"))
        model_path = entries[task].response.model.path
        model = load_solid_earth_numerical_model(model_path.stem, model_path.parent)
        profiles[str(record["name"])] = physical_profiles(model)

        if "3" in figures and task in tasks:

            family = rheology_family(record)

            if family in moduli:

                raise ValueError(
                    "Figure 3 requires exactly one explicit model per rheology family."
                )

            directory = data_destination / task
            save_modulus_profiles(model, np.array([10.0, 100.0, 1000.0]), directory)
            moduli[family] = read_modulus_layers(directory)

    if "3" in figures and set(moduli) != set(FAMILY_COLORS):

        raise ValueError(
            "Figure 3 requires explicit elastic, Maxwell, transient and combined tasks."
        )

    return profiles, moduli


def export_profiles(
    producer: Path,
    tasks: tuple[str, ...],
    figures: tuple[str, ...],
    destination: Path,
    data_destination: Path,
    modulus_reference: str | None = None,
) -> Path:
    """
    Evaluates saved physical models without integrating Love numbers or changing producer products.
    """

    root = current_revision(producer.resolve())
    profiles, moduli = profile_inputs(
        root,
        tasks,
        tuple(number for number in figures if number != "3") if modulus_reference else figures,
        data_destination,
    )

    if modulus_reference is not None and "3" in figures:

        moduli = reference_moduli(root, modulus_reference, data_destination)
    destination.mkdir(parents=True, exist_ok=False)
    collection_sha256 = read_collection(root / "collection.json").collection.sha256

    inventory = {}

    for number in figures:

        figure = (
            plot_radial_profiles(profiles) if number == "2" else plot_compliance_families(moduli)
        )
        inventory[number] = export_figure(figure, destination / f"figure_{number}")

    return finish_export(
        destination,
        {
            "figures": inventory,
            "source": str(root),
            "tasks": (
                [entry.task_id for entry in read_collection(root / "collection.json").entries]
                if "2" in figures
                else list(tasks)
            ),
            "profile_selection": (
                "All saved models; distinct fundamental curves with dashed asthenosphere variations"
            ),
            "modulus_reference": modulus_reference,
            "component_variants": "Four component choices on fixed physical reference profiles",
            "collection_sha256": collection_sha256,
            "modulus_data": str(data_destination) if "3" in figures else None,
            "evaluation": "Implemented ALNA modulus on saved profiles; no reintegration",
        },
    )
