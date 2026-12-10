"""
Validates each library's explicit test inventory and runs the requested categories.
"""

import tomllib
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from dataclasses import dataclass
from math import isfinite
from os import environ
from pathlib import Path
from subprocess import run
from typing import Literal

from numerical_runtime import configure_numerical_threads
from validation_graph import (
    parse_strings,
    table,
    validation_dependencies,
    validation_order,
)

TestCategory = Literal["mandatory", "scientific", "figures"]
CATEGORIES: tuple[TestCategory, ...] = ("mandatory", "scientific", "figures")
WORKSPACE_PYTHON = Path(__file__).resolve().parents[1] / "workspace_venv" / "bin" / "python"
EXCLUDED_DIRECTORIES = {
    ".git",
    ".cache",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
    "workspace_venv",
    ".venv",
    "venv",
    "env",
    ".tox",
    ".nox",
}


@dataclass(frozen=True)
class TestSuite:
    """
    Records validated test files and category-specific pytest arguments.
    """

    category: TestCategory
    files: tuple[Path, ...]
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class CheckPolicy:
    """
    Records a library's explicit static scope and case-sensitive runtime import.
    """

    static_files: tuple[Path, ...] | None
    import_name: str


def load_check_policy(library: Path) -> CheckPolicy:
    """
    Defaults to full static checks and validates any library-owned exception before execution.
    """

    library = library.resolve()
    project: object = tomllib.loads((library / "pyproject.toml").read_text(encoding="utf-8"))
    workspace = table(project, "project")

    for key in ("tool", "workspace"):

        workspace = table(workspace.get(key), f"{library.name}.{key}")

    settings = table(workspace.get("checks", {}), f"{library.name}.checks")

    if set(settings) - {"static_files", "import_name"}:

        raise ValueError(f"{library.name}.checks: only static_files and import_name are supported.")

    import_name = settings.get("import_name", library.name)

    if not isinstance(import_name, str) or not all(
        part.isidentifier() for part in import_name.split(".")
    ):

        raise ValueError(f"{library.name}.checks.import_name must be a Python module name.")

    files = None

    if "static_files" in settings:

        paths = parse_strings(settings["static_files"], f"{library.name}.checks.static_files")
        files = tuple((library / filename).resolve() for filename in paths)

        for filename, path in zip(paths, files):

            if (
                Path(filename).is_absolute()
                or not path.is_relative_to(library)
                or path.suffix not in {".py", ".pyi"}
                or not path.is_file()
                or EXCLUDED_DIRECTORIES.intersection(path.relative_to(library).parts)
            ):

                raise ValueError(f"Invalid static-check file in {library.name}: {filename}.")

        if len(set(files)) != len(files):

            raise ValueError(f"{library.name}.checks.static_files contains duplicate files.")

    return CheckPolicy(static_files=files, import_name=import_name)


def load_test_suites(library: Path) -> tuple[TestSuite, ...]:
    """
    Requires every test module to belong to exactly one declared category.
    """

    library = library.resolve()
    load_check_policy(library)
    project: object = tomllib.loads((library / "pyproject.toml").read_text(encoding="utf-8"))
    categories = table(project, "project")

    for key in ("tool", "workspace", "tests"):

        categories = table(categories.get(key), f"{library.name}.{key}")

    if set(categories) != set(CATEGORIES):

        raise ValueError(
            f"{library.name}: declare mandatory, scientific, and figures test categories."
        )

    assigned: set[Path] = set()
    suites: list[TestSuite] = []

    for category in CATEGORIES:

        settings = table(categories[category], f"{library.name}.{category}")

        if set(settings) - {"files", "args"}:

            raise ValueError(f"{library.name}.{category}: only files and args are supported.")

        filenames = parse_strings(settings.get("files"), f"{library.name}.{category}.files")
        arguments = parse_strings(settings.get("args", []), f"{library.name}.{category}.args")
        files: list[Path] = []

        for filename in filenames:

            path = (library / filename).resolve()

            if Path(filename).is_absolute() or not path.is_relative_to(library):

                raise ValueError(f"Test files must stay inside {library.name}: {filename}.")

            if path.suffix != ".py" or not path.is_file():

                raise ValueError(f"Missing Python test file: {path}.")

            if path in assigned:

                raise ValueError(f"Test file is assigned more than once: {path}.")

            assigned.add(path)
            files.append(path)

        suites.append(TestSuite(category=category, files=tuple(files), arguments=arguments))

    discovered = {
        path.resolve()
        for path in library.rglob("*.py")
        if not EXCLUDED_DIRECTORIES.intersection(path.relative_to(library).parts)
        and (path.stem == "tests" or path.stem.startswith(("test_", "tests_")))
    }
    unassigned = sorted(str(path.relative_to(library)) for path in discovered - assigned)

    if unassigned:

        raise ValueError(f"{library.name}: uncategorized test modules: {', '.join(unassigned)}.")

    return tuple(suites)


def category_enabled(category: TestCategory, scientific: bool, figures: bool) -> bool:
    """
    Selects figures alone, or mandatory tests with optional scientific computations.
    """

    if figures:

        return category == "figures"

    return category == "mandatory" or (category == "scientific" and scientific)


def run_test_suites(
    library: Path,
    suites: tuple[TestSuite, ...],
    scientific: bool,
    slurm: bool = False,
    figures: bool = False,
    duration: float | None = None,
    time_step: float | None = None,
) -> int:
    """
    Runs explicit files in category order, stopping dependent categories after failure.
    """

    status = 0

    for suite in suites:

        if not suite.files or not category_enabled(suite.category, scientific, figures):

            continue

        arguments = suite.arguments

        if (
            environ.get("WORKSPACE_GRACE_STAGE", "both") == "ddk5"
            and suite.category == "scientific"
            and library.name in {"pygfotoolbox", "load_models"}
        ):

            arguments += ("-m", "not mssa")

        if slurm and library.name == "alna" and suite.category == "scientific":

            arguments += ("--account", "grgs")

        if library.name == "mantle_convection" and suite.category == "scientific":

            for option, value in (("--duration", duration), ("--time_step", time_step)):

                if value is not None:

                    arguments += (option, str(value))

        print(f"{library.name}: running {suite.category} tests", flush=True)
        result = run(
            [
                str(WORKSPACE_PYTHON),
                "-m",
                "pytest",
                *(str(path.relative_to(library)) for path in suite.files),
                *arguments,
            ],
            cwd=library,
            env=dict(environ, WORKSPACE_VALIDATION_LIBRARY=str(library.resolve())),
            check=False,
        )

        if result.returncode:

            return 1

    return status


def positive_time(value: str) -> float:
    """
    Validates finite positive convection schedule options before any checks run.
    """

    result = float(value)

    if not isfinite(result) or result <= 0:

        raise ArgumentTypeError("Simulation time values must be finite and positive.")

    return result


def execute_plans(
    plans: list[tuple[Path, tuple[TestSuite, ...]]], requested: set[Path], options: Namespace
) -> int:
    """
    Reports inventories or executes validated plans while propagating prerequisite failures.
    """

    status = 0
    failed: set[Path] = set()
    prerequisites = {path for library, _ in plans for path in validation_dependencies(library)}

    for library, suites in plans:

        if options.list_tests is True:

            for suite in suites:

                enabled = category_enabled(
                    suite.category, options.scientific is True, options.figures is True
                )
                selection = "enabled" if enabled else "disabled"
                filenames = ", ".join(str(path.relative_to(library)) for path in suite.files)
                print(f"{library.name}: {suite.category} ({selection}): {filenames or '(none)'}")

        else:

            if failed.intersection(validation_dependencies(library)):

                print(f"{library.name}: BLOCKED by failed validation prerequisites", flush=True)
                failed.add(library)
                status = 1
                continue

            if options.figures and library in prerequisites:

                if run_test_suites(library, suites, scientific=False):

                    failed.add(library)
                    status = 1
                    continue

            if options.figures and library not in requested:

                continue

            result = run_test_suites(
                library=library,
                suites=suites,
                scientific=options.scientific is True,
                slurm=options.slurm is True,
                figures=options.figures is True,
                duration=options.duration,
                time_step=options.time_step,
            )

            if result:

                failed.add(library)
                status = 1

    return status


def main() -> None:
    """
    Lists validated inventories or runs mandatory tests and explicitly requested scientific tests.
    """

    parser = ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scientific", action="store_true")
    selection.add_argument("--figures", action="store_true")
    parser.add_argument("--slurm", action="store_true")
    parser.add_argument("--list", action="store_true", dest="list_tests")
    parser.add_argument("--order", action="store_true", help="Print expanded validation order.")
    parser.add_argument("--prerequisites", action="store_true", help="Print direct prerequisites.")
    parser.add_argument(
        "--single", action="store_true", help="Internal: shell has gated prerequisites."
    )
    parser.add_argument("--duration", type=positive_time, help="Convection duration (default: 1).")
    parser.add_argument(
        "--time_step", type=positive_time, help="Convection time step (default: 0.1)."
    )
    parser.add_argument("libraries", nargs="+")
    args = parser.parse_args()

    if args.slurm is True and args.scientific is not True:

        parser.error("--slurm requires --scientific")

    libraries = tuple(Path(path).resolve() for path in parse_strings(args.libraries, "libraries"))
    requested = set(libraries)

    try:

        if args.prerequisites:

            for library in libraries:

                print("\n".join(path.name for path in validation_dependencies(library)))

            return

        if not args.single:

            libraries = validation_order(libraries)

        plans = [(library, load_test_suites(library=library)) for library in libraries]

        if args.order:

            print("\n".join(library.name for library in libraries))
            return

    except (OSError, ValueError) as exception:

        parser.error(str(exception))

    if not args.list_tests:

        try:

            configure_numerical_threads()

        except (OSError, ValueError) as exception:

            parser.error(str(exception))

    parser.exit(status=execute_plans(plans, requested, args))


if __name__ == "__main__":

    main()
