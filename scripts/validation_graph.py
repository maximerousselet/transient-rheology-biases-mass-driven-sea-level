"""
Parses workspace metadata and orders library validation prerequisites.
"""

import tomllib
from pathlib import Path
from typing import TypeGuard


def is_table(value: object) -> TypeGuard[dict[str, object]]:
    """
    Narrows a TOML table before using its keys or values.
    """

    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def table(value: object, label: str) -> dict[str, object]:
    """
    Requires a configuration table at the named boundary.
    """

    if not is_table(value):

        raise ValueError(f"{label} must be a TOML table.")

    return value


def is_string_list(value: object) -> TypeGuard[list[str]]:
    """
    Narrows decoded arrays only after validating every element.
    """

    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def parse_strings(value: object, label: str) -> tuple[str, ...]:
    """
    Validates a list of paths or arguments before constructing commands.
    """

    if not is_string_list(value):

        raise ValueError(f"{label} must be a list of strings.")

    return tuple(value)


def validation_dependencies(library: Path) -> tuple[Path, ...]:
    """
    Reads local validation prerequisites, including file-based scientific interfaces.
    """

    project = tomllib.loads((library / "pyproject.toml").read_text(encoding="utf-8"))
    workspace = table(table(project.get("tool"), "tool").get("workspace"), "workspace")
    settings = table(workspace.get("validation", {}), f"{library.name}.validation")

    if set(settings) - {"requires"}:

        raise ValueError(f"{library.name}.validation supports only requires.")

    names = parse_strings(settings.get("requires", []), f"{library.name}.validation.requires")
    dependencies = []

    for name in names:

        path = library.parent / name

        if (
            not name.isidentifier()
            or path.resolve().parent != library.parent.resolve()
            or not (path / "pyproject.toml").is_file()
        ):

            raise ValueError(f"Invalid validation prerequisite for {library.name}: {name}.")

        dependencies.append(path.resolve())

    return tuple(dependencies)


def validation_order(libraries: tuple[Path, ...]) -> tuple[Path, ...]:
    """
    Expands prerequisites once and rejects cycles before executing any checks.
    """

    ordered: list[Path] = []
    visiting: set[Path] = set()

    def visit(library: Path) -> None:
        """
        Visits prerequisites before recording their consumer.
        """

        if library in visiting:

            raise ValueError(f"Validation dependency cycle at {library.name}.")

        if library in ordered:

            return

        visiting.add(library)

        for dependency in validation_dependencies(library):

            visit(dependency)

        visiting.remove(library)
        ordered.append(library)

    for library in libraries:

        visit(library)

    return tuple(ordered)


def scientific_selection(libraries: set[Path], requested: set[Path]) -> bool:
    """
    Detects explicit scientific test files so direct pytest validates the matching upstream scope.
    """

    for library in libraries:

        project: object = tomllib.loads((library / "pyproject.toml").read_text(encoding="utf-8"))
        settings = table(project, "project")

        for key in ("tool", "workspace", "tests", "scientific"):

            settings = table(settings.get(key), f"{library.name}.{key}")

        names = parse_strings(settings.get("files"), f"{library.name}.scientific.files")

        if requested.intersection((library / name).resolve() for name in names):

            return True

    return False
