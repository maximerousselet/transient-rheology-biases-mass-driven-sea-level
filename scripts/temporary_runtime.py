"""
Routes workspace temporary files and Matplotlib caches into configured common_data storage.
"""

import os
import sys
import sysconfig
from pathlib import Path

DATA_CONFIGURATION = Path(__file__).resolve().parents[1] / "data_path.txt"


def temporary_settings(configuration: Path = DATA_CONFIGURATION) -> dict[str, str]:
    """
    Resolves temporary storage without importing scientific libraries or creating directories.
    """

    lines = configuration.read_text(encoding="utf-8").splitlines()

    if len(lines) != 1 or not lines[0].strip():

        raise ValueError("Data configuration requires one absolute directory path.")

    parent = Path(lines[0].strip()).expanduser()

    if not parent.is_absolute():

        raise ValueError("The common_data parent must be absolute.")

    root = parent.resolve() / "common_data" / "tmp"
    return {
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
        "MPLCONFIGDIR": str(root / "matplotlib"),
    }


def configure_temporary_storage(configuration: Path = DATA_CONFIGURATION) -> None:
    """
    Overrides inherited temporary locations before Python libraries initialize their caches.
    """

    settings = temporary_settings(configuration)
    Path(settings["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    os.environ.update(settings)


def startup_temporary_storage(configuration: Path = DATA_CONFIGURATION) -> None:
    """
    Stops interpreter startup if configured temporary storage cannot be initialized.
    """

    try:

        configure_temporary_storage(configuration)

    except (OSError, ValueError) as error:

        print(f"Invalid workspace temporary storage: {error}", file=sys.stderr, flush=True)
        os._exit(2)


def install_startup_hook(
    site_packages: Path | None = None, configuration: Path = DATA_CONFIGURATION
) -> Path:
    """
    Installs temporary storage setup in the workspace interpreter only.
    """

    if site_packages is None and sys.prefix == sys.base_prefix:

        raise ValueError("Install temporary storage with the workspace virtual environment.")

    temporary_settings(configuration)
    directory = site_packages if site_packages is not None else Path(sysconfig.get_path("purelib"))
    destination = directory / "02_workspace_temporary_storage.pth"
    destination.write_text(
        f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})"
        f'["startup_temporary_storage"](__import__("pathlib").Path({str(configuration)!r}))\n',
        encoding="utf-8",
    )
    return destination


def main() -> None:
    """
    Prints environment assignments for shell launchers or installs the Python startup hook.
    """

    if sys.argv[1:] == ["--install-startup"]:

        install_startup_hook()
        return

    if sys.argv[1:]:

        raise SystemExit("Expected no arguments or --install-startup.")

    configure_temporary_storage()

    for name, value in temporary_settings().items():

        print(f"{name}={value}")


if __name__ == "__main__":

    main()
