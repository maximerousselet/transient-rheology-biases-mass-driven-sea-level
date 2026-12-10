"""
Arborescence and common constants configuration.
"""

from enum import Enum
from pathlib import Path
from typing import Literal

from .configuration import WORKSPACE_PATH, read_data_root


class SolidEarthModelPart(Enum):
    """
    Available model parts.
    """

    ATTENUATION = "attenuation"
    ELASTIC = "elastic"
    TRANSIENT = "transient"
    VISCOUS = "viscous"


MODELS = {
    "elastic": "PREM",
    "attenuation": "Resovsky",
    "transient": "unif_asth_non_asth",
    "viscous": "VM7",
}
SOLID_EARTH_MODEL_PROFILES = MODELS.keys()

# Legacy discovery roots; use output_directory for new persistent products.
DATA_PATH_TXT_PATH = WORKSPACE_PATH
ROOT_PATH = read_data_root()
DATA_PATH = ROOT_PATH.joinpath("common_data")
TEST_PATH = DATA_PATH / "data" / "mandatory_tests" / "symbolic_base_models"
FIGURES_PATH = DATA_PATH.joinpath("figures")


def output_directory(
    library: str,
    usage: Literal["mandatory_tests", "scientific_tests", "scripts"] = "scripts",
    kind: Literal["data", "figures"] = "data",
) -> Path:
    """
    Resolves a library's persistent output root without creating directories.
    """

    if not library.isidentifier() or usage not in {
        "mandatory_tests",
        "scientific_tests",
        "scripts",
    }:

        raise ValueError("Expected a library identifier and a supported output usage.")

    if kind not in {"data", "figures"}:

        raise ValueError("Output kind must be data or figures.")

    return DATA_PATH / kind / usage / library


def validate_output_directory(path: Path, library: str | None = None, kind: str = "data") -> None:
    """
    Checks ownership and category for configured outputs; explicit external exports stay portable.
    """

    root = DATA_PATH.resolve()
    resolved = path.resolve()

    if path.absolute().is_relative_to(root) and not resolved.is_relative_to(root):

        raise ValueError("Configured outputs cannot escape common_data through symlinks.")

    if not resolved.is_relative_to(root):

        return

    relative = resolved.relative_to(root)
    parts = relative.parts

    if parts and parts[0] == "tmp":

        return

    if (
        len(parts) < 3
        or parts[0] != kind
        or parts[1] not in {"mandatory_tests", "scientific_tests", "scripts"}
        or not parts[2].isidentifier()
    ):

        raise ValueError(
            f"Configured outputs must use {kind}/USAGE/{library or '<library>'}/ below common_data."
        )

    if library is not None and parts[2] != library:

        raise ValueError("Configured outputs belong to a different library.")
