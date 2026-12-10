"""
Loads editable numerical thread limits before workspace commands import numerical libraries.
"""

import os
import sys
import sysconfig
import tomllib
from pathlib import Path

THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
DEFAULT_CONFIGURATION = Path(__file__).resolve().parents[1] / "config/numerical_threads.toml"


def numerical_thread_settings(configuration: Path | None = None) -> dict[str, str]:
    """
    Requires all known thread controls as positive integers, rejecting missing or unknown settings.
    """

    source = configuration

    if source is None:

        source = Path(os.environ.get("WORKSPACE_NUMERICAL_CONFIG", str(DEFAULT_CONFIGURATION)))

    with source.open("rb") as stream:

        record = tomllib.load(stream)

    threads: object = record.get("threads")

    if set(record) != {"threads"} or not isinstance(threads, dict):

        raise ValueError("Numerical configuration requires only a threads table.")

    if set(threads) != set(THREAD_VARIABLES):

        raise ValueError("Numerical configuration must declare exactly the six thread variables.")

    result: dict[str, str] = {}

    for name in THREAD_VARIABLES:

        value: object = threads[name]

        if isinstance(value, bool) or not isinstance(value, int) or value < 1:

            raise ValueError(f"{name} must be a positive integer.")

        result[name] = str(value)

    return result


def configure_numerical_threads(configuration: Path | None = None) -> None:
    """
    Applies configured values over inherited settings before any numerical imports or subprocesses.
    """

    os.environ.update(numerical_thread_settings(configuration))


def startup_numerical_threads() -> None:
    """
    Applies startup settings and exits on invalid configuration instead of continuing unconfigured.
    """

    try:

        configure_numerical_threads()

    except (OSError, ValueError) as error:

        print(f"Invalid numerical thread configuration: {error}", file=sys.stderr, flush=True)
        os._exit(2)


def install_startup_hook(site_packages: Path | None = None) -> Path:
    """
    Installs an early workspace-only startup hook; explicit destinations support isolated tests.
    """

    if site_packages is None and sys.prefix == sys.base_prefix:

        raise ValueError(
            "Install numerical startup settings with the workspace virtual environment."
        )

    numerical_thread_settings()
    directory = site_packages if site_packages is not None else Path(sysconfig.get_path("purelib"))
    destination = directory / "00_workspace_numerical_threads.pth"
    destination.write_text(
        f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})"
        '["startup_numerical_threads"]()\n',
        encoding="utf-8",
    )

    return destination


def main() -> None:
    """
    Prints validated literal assignments for shell entry points, without evaluating shell code.
    """

    try:

        if sys.argv[1:] == ["--install-startup"]:

            install_startup_hook()
            return

        if sys.argv[1:]:

            raise ValueError("Expected no arguments or --install-startup.")

        settings = numerical_thread_settings()

    except (OSError, ValueError) as error:

        print(f"Invalid numerical thread configuration: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    for name, value in settings.items():

        print(f"{name}={value}")


if __name__ == "__main__":

    main()
