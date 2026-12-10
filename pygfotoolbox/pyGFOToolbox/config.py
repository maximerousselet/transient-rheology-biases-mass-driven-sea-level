"""
Resolves bundled resources and external mission data independently of the launch directory.
"""

import os
from pathlib import Path

__all__ = [
    "read_mission_root",
    "here_dir",
    "example_dir",
    "mission_dir",
    "data_dir",
    "temp_dir",
    "cache_dir",
    "trends_dir",
    "trend_figures_dir",
    "checkpoint_dir",
    "source_input_dir",
    "input_cache_dir",
    "resource_dir",
    "test_data_dir",
]


def read_mission_root(configuration_file: Path | None = None) -> Path:
    """
    Reads the absolute common_data parent from the workspace's single configuration file.
    """

    configuration = configuration_file or Path(__file__).resolve().parents[2] / "data_path.txt"

    if not configuration.is_file():

        raise FileNotFoundError(
            f"Missing data configuration: {configuration}. Configure the workspace first."
        )

    lines = configuration.read_text(encoding="utf-8").splitlines()

    if len(lines) != 1 or not lines[0].strip():

        raise ValueError("Data configuration must contain exactly one absolute directory path.")

    parent = Path(lines[0].strip()).expanduser()

    if not parent.is_absolute():

        raise ValueError("The parent directory for common_data must be an absolute path.")

    parent = parent.resolve()
    mission = parent / "common_data" / "data" / "scripts" / "pygfotoolbox" / "GRACE(-FO)"

    legacy = parent / "common_data" / "GRACE(-FO)"

    if not mission.exists() and legacy.is_dir():

        mission = legacy

    for directory in (parent, parent / "common_data", parent / "common_data" / "data", mission):

        if directory.exists() and not directory.is_dir():

            raise NotADirectoryError(f"Scientific data location is not a directory: {directory}.")

    return mission


here_dir = os.path.dirname(os.path.abspath(__file__))
example_dir = os.path.join(os.path.dirname(here_dir), "examples")
mission_dir = os.fspath(read_mission_root())
data_dir = os.path.join(mission_dir, "Data")
temp_dir = os.path.join(mission_dir, "Temp")
cache_dir = os.path.join(mission_dir, "cache")
load_model_stage = Path("load_models") / "processing_centers_elastic_solutions" / "trends"
common_data_dir = Path(mission_dir).parent

if common_data_dir.name == "pygfotoolbox":

    common_data_dir = common_data_dir.parents[2]

if common_data_dir.name == "data":

    common_data_dir = common_data_dir.parent

trends_dir = os.fspath(common_data_dir / "data" / "scripts" / load_model_stage)
trend_figures_dir = os.fspath(common_data_dir / "figures" / "scripts" / load_model_stage)
checkpoint_dir = os.path.join(mission_dir, "grace_checkpoints")
os.makedirs(cache_dir, exist_ok=True)

source_input_dir = os.path.join(here_dir, "data")
input_cache_dir = os.path.join(source_input_dir, "cache")
resource_dir = os.path.join(source_input_dir, "resources")
test_data_dir = os.path.join(source_input_dir, "tests", "data")

# Authoritative resources stay in the workspace; resources.tsv pins their exact contents.
_apply_ddk_filter_dir = os.path.join(resource_dir, "kernels", "DDK")
_apply_ddk_filter_file = os.path.join(_apply_ddk_filter_dir, "DDK{:1d}.ddk")
_LE_filter_dir = os.path.join(resource_dir, "kernels", "LE")
_LE_filter_file = os.path.join(_LE_filter_dir, "coefficients_LE_FILTER_DDK{:1d}.csv")
_Lover_number_file = os.path.join(resource_dir, "love_numbers", "Load_Love2_CF.dat")
