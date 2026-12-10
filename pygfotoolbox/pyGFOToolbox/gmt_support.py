"""
Reports missing optional PyGMT or native GMT before starting a plotting operation.
"""

import shutil
import subprocess
import sys
from importlib.util import find_spec

__all__ = ["require_gmt", "require_native_gmt"]


def require_gmt() -> None:
    """
    Checks the optional plotting engine in a subprocess without loading it into the caller.
    """

    if find_spec("pygmt") is None:

        raise RuntimeError(
            "PyGMT plotting is not installed. Install native GMT >=6.5, then run "
            "bash scripts/bootstrap.sh --gmt, or select engine='cartopy'."
        )

    probe = "import pygmt; from pygmt.clib import Session;\nwith Session(): pass"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode:

        raise RuntimeError(
            "PyGMT is installed but its native GMT library cannot be loaded. Install GMT >=6.5 "
            "and configure its library path, then rerun bash scripts/bootstrap.sh --gmt."
        )


def require_native_gmt() -> None:
    """
    Checks the installed GMT executable before adding the optional Python binding.
    """

    executable = shutil.which("gmt")

    if executable is None:

        raise RuntimeError("Native GMT >=6.5 is required for --gmt. Install GMT first.")

    result = subprocess.run([executable, "--version"], capture_output=True, text=True, check=True)
    parts = result.stdout.strip().split(".")

    if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):

        raise RuntimeError("Could not determine the installed GMT version.")

    if tuple(int(part) for part in parts[:2]) < (6, 5):

        raise RuntimeError("Native GMT >=6.5 is required for the pinned PyGMT version.")


if __name__ == "__main__":

    try:

        if "--native" in sys.argv[1:]:

            require_native_gmt()

        else:

            require_gmt()

    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:

        sys.exit(str(error))
