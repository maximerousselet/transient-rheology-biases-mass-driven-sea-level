"""
Resolves manuscript selections from certified study records rather than fixed task identities.
"""

from pathlib import Path

from load_models.study_collection import CertifiedCollection
from load_models.study_records import Json, mapping, read_json


def constant_parameter(layer: dict[str, Json], symbol: str) -> float:
    """
    Reads one physical constant polynomial without interpreting a parameter override as a profile.
    """

    values = mapping(layer["polynomials"])[symbol]

    if not isinstance(values, list) or not values or not isinstance(values[0], (int, float)):

        raise ValueError("End-member selection requires a numeric physical polynomial.")

    if any(value != 0 for value in values[1:]):

        raise ValueError("End-member selection requires constant regional parameters.")

    return float(values[0])


def corner_coordinates(model: dict[str, Json]) -> tuple[float, float, float, float]:
    """
    Reads alpha in both regions, relaxed asthenosphere modulus ratio and Maxwell viscosity.
    """

    layers = model["layer_models"]

    if not isinstance(layers, list):

        raise ValueError("Saved physical models require layer records.")

    asthenosphere = [
        mapping(layer)
        for layer in layers
        if "ASTHENOSPHERE" in str(mapping(layer)["name"]).split("___")
    ]
    mantle = [
        mapping(layer)
        for layer in layers
        if "NON-ASTH-MANTLE" in str(mapping(layer)["name"]).split("___")
    ]
    return (
        constant_parameter(asthenosphere[0], r"\alpha"),
        constant_parameter(mantle[0], r"\alpha"),
        1 / (1 + constant_parameter(asthenosphere[0], r"\Delta")),
        min(constant_parameter(layer, r"\eta_m") for layer in asthenosphere),
    )


def batch_corners(root: Path, collection: CertifiedCollection) -> tuple[str, str]:
    """
    Selects the approved opposite batch corners with fixed VM7 and Resovsky source profiles.
    """

    candidates = {}
    descriptions = (
        Path(__file__).resolve().parents[2] / "alna/solid_earth_model_profile_descriptions"
    )
    profiles = {
        "attenuation": read_json(descriptions / "attenuation/Resovsky.json"),
        "viscous": read_json(descriptions / "viscous/VM7.json"),
    }

    for entry in collection.targets:

        record = mapping(read_json(root / "tasks" / f"{entry.task_id}.json"))
        flags = mapping(record["components"])

        if not flags["viscous_component"] or not flags["transient_component"]:

            continue

        saved_profiles = mapping(record["profiles"])

        if any(
            read_json(root / str(mapping(saved_profiles[key])["path"])) != profile
            for key, profile in profiles.items()
        ):

            continue

        candidates[entry.task_id] = corner_coordinates(
            mapping(read_json(entry.response.model.path))
        )

    if not candidates:

        raise ValueError("Selected study has no combined VM7/Resovsky end-member candidates.")

    upper = tuple(
        (min if index == 3 else max)(row[index] for row in candidates.values())
        for index in range(4)
    )
    lower = tuple(
        (max if index == 3 else min)(row[index] for row in candidates.values())
        for index in range(4)
    )
    selected = []

    for corner in (upper, lower):

        matches = [task for task, row in candidates.items() if row == corner]

        if len(matches) != 1:

            raise ValueError("Study end-member must identify exactly one certified physical model.")

        selected.append(matches[0])

    return selected[0], selected[1]
