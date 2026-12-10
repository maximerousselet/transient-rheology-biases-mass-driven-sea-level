"""
Gates direct library pytest execution on successful upstream workspace validation.
"""

from os import environ
from pathlib import Path
from subprocess import run

from pytest import Session, StashKey
from pytest import exit as pytest_exit

from validation_graph import scientific_selection, validation_dependencies

WORKSPACE = Path(__file__).resolve().parents[1]
VALIDATED = StashKey[bool]()


def pytest_sessionstart(session: Session) -> None:
    """
    Validates prerequisites before collection unless the ordered runner already gated this library.
    """

    if session.config.option.collectonly or session.config.stash.get(VALIDATED, False):

        return

    libraries: set[Path] = set()
    requested: set[Path] = set()

    for argument in session.config.args:

        path = Path(argument.split("::", maxsplit=1)[0]).resolve()
        requested.add(path)

        if not path.is_relative_to(WORKSPACE):

            continue

        if path == WORKSPACE:

            pytest_exit(
                "Name explicit library test files; workspace-wide discovery is disabled.",
                returncode=2,
            )

        relative = path.relative_to(WORKSPACE)

        if relative.parts:

            library = WORKSPACE / relative.parts[0]

            if (library / "pyproject.toml").is_file():

                libraries.add(library)

    verified = environ.get("WORKSPACE_VALIDATION_LIBRARY")

    if verified and libraries == {Path(verified).resolve()}:

        session.config.stash[VALIDATED] = True
        return

    try:

        prerequisites = sorted(
            {path.name for library in libraries for path in validation_dependencies(library)}
        )
        flags = ("--scientific",) if scientific_selection(libraries, requested) else ()

        if environ.get("WORKSPACE_VALIDATION_RUNTIME_ONLY") == "1":

            flags = ("--runtime-only", *flags)

    except (OSError, ValueError) as exception:

        pytest_exit(str(exception), returncode=2)

    if prerequisites:

        result = run(
            ["bash", str(WORKSPACE / "scripts/check.sh"), *flags, *prerequisites],
            cwd=WORKSPACE,
            check=False,
        )

        if result.returncode:

            pytest_exit("Library tests blocked by failed upstream validation.", returncode=1)

    session.config.stash[VALIDATED] = True
