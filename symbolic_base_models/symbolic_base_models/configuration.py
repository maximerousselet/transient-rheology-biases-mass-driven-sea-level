"""
Validates the workspace's single machine-local scientific data setting.
"""

from argparse import ArgumentParser
from pathlib import Path

WORKSPACE_PATH = Path(__file__).resolve().parents[2]
DATA_CONFIGURATION_FILE = WORKSPACE_PATH / "data_path.txt"


def parse_data_root(value: str) -> Path:
    """
    Requires one absolute parent directory for common_data.
    """

    lines = value.splitlines()

    if len(lines) != 1 or not lines[0].strip():

        raise ValueError("Data configuration must contain exactly one absolute directory path.")

    root = Path(lines[0].strip()).expanduser()

    if not root.is_absolute():

        raise ValueError("The parent directory for common_data must be an absolute path.")

    root = root.resolve()

    for directory in (root, root / "common_data"):

        if directory.exists() and not directory.is_dir():

            raise NotADirectoryError(f"Scientific data location is not a directory: {directory}.")

    return root


def read_data_root(config_file: Path = DATA_CONFIGURATION_FILE) -> Path:
    """
    Reads the configured data parent independently of the launch directory.
    """

    if not config_file.is_file():

        raise FileNotFoundError(
            f"Missing data configuration: {config_file}. Run bash scripts/bootstrap.sh "
            "from the workspace, or invoke that script by its absolute path."
        )

    return parse_data_root(config_file.read_text(encoding="utf-8"))


def configure_data_root(
    config_file: Path = DATA_CONFIGURATION_FILE, data_parent: Path | None = None
) -> Path:
    """
    Saves the initial choice once and reuses existing configuration without prompting.
    """

    configured = config_file.exists()

    if configured:

        root = read_data_root(config_file=config_file)

        if data_parent is not None and parse_data_root(str(data_parent)) != root:

            raise ValueError(f"Data location is already configured in {config_file}.")

    else:

        if data_parent is None:

            try:

                value = input("Absolute parent directory for common_data (one-time setup): ")

            except EOFError as exception:

                raise ValueError(
                    "Initial setup needs a data location. Run bootstrap interactively or pass "
                    "--data-parent /absolute/directory."
                ) from exception

        else:

            value = str(data_parent)

        root = parse_data_root(value)

    data_directory = root / "common_data"

    if not data_directory.is_dir():

        data_directory.mkdir(parents=True, exist_ok=True)

    if not configured:

        with config_file.open("x", encoding="utf-8") as configuration:

            configuration.write(f"{root}\n")

    return data_directory


def main() -> None:
    """
    Configures data before editable installation without importing scientific dependencies.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-parent", type=Path, help="Initial parent directory for common_data."
    )
    args = parser.parse_args()
    data_parent = args.data_parent

    if data_parent is not None and not isinstance(data_parent, Path):

        parser.error("--data-parent must be a directory path.")

    try:

        data_directory = configure_data_root(data_parent=data_parent)

    except (OSError, ValueError) as exception:

        parser.exit(status=1, message=f"Data configuration failed: {exception}\n")

    print(f"Scientific data directory: {data_directory}")


if __name__ == "__main__":

    main()
