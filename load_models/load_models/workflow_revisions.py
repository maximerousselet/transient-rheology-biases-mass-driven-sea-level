"""
Selects immutable workflow revisions beneath reusable named output directories.
"""

from pathlib import Path

from .study_records import (
    FileRef,
    atomic_json,
    decode,
    digest,
    exact,
    file_ref,
    read_json,
    study_lock,
    wire,
)

__all__ = ["prepare_revision", "activate_revision", "current_revision"]


def prepare_revision(root: Path, configuration: object, runtime: object) -> Path:
    """
    Freezes a configuration/runtime binding without changing the selected revision.
    """

    record = {"schema": "workflow.revision/v1", "configuration": configuration, "runtime": runtime}
    revision = root.resolve() / "revisions" / digest(record)

    with study_lock(root, "revision"):

        atomic_json(revision / "revision.json", record)

    return revision


def activate_revision(root: Path, revision: Path) -> None:
    """
    Selects a prepared revision atomically while retaining every earlier selection's files.
    """

    root = root.resolve()
    revision = revision.resolve()

    if revision.parent != root / "revisions":

        raise ValueError("Selected revision must belong to the named workflow root.")
    reference = file_ref(revision / "revision.json", root, "workflow_revision")

    if revision.name != reference.sha256:

        raise ValueError("Revision directory differs from its configuration/runtime identity.")

    with study_lock(root, "revision"):

        atomic_json(
            root / "current.json",
            {"schema": "workflow.selection/v1", "revision": wire(reference)},
            replace=True,
        )


def current_revision(root: Path) -> Path:
    """
    Resolves a verified explicit selection, retaining support for historical unversioned roots.
    """

    root = root.resolve()

    if not (root / "current.json").exists():

        return root
    record = exact(read_json(root / "current.json"), "schema revision")

    if record["schema"] != "workflow.selection/v1":

        raise ValueError("Unsupported workflow selection schema.")
    reference = decode(FileRef, record["revision"])

    if reference.role != "workflow_revision":

        raise ValueError("Invalid workflow revision reference role.")
    source = reference.source(root, owned=True, role="workflow_revision")
    revision = source.path.parent

    if revision.parent != root / "revisions" or revision.name != reference.sha256:

        raise ValueError("Invalid workflow revision selection.")
    return revision
