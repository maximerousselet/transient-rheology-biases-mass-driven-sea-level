"""
Checks resident-response validation, strict independent audits and atomic publication receipts.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from tests_studies import execution_request, study_recipe

from alna import collections, frozen_studies
from alna.collections import CompletionVerifier, object_record, verify_completion
from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.model_io import write_numerical_model
from alna.solid_earth_model import SolidEarthNumericalModel
from alna.studies import (
    finalize_study,
    prepare_study,
    run_selected_task,
    study_progress,
)
from alna.study_records import Json, digest, file_hash, file_ref, record, runtime_identity
from symbolic_base_models.indexed_records import IndexedRecord


def run_prepared_task(root: Path, task_id: str) -> Path:
    """
    Exercises the selected-task lifecycle shared by authenticated frozen workers.
    """

    task = object_record(root / "tasks" / f"{task_id}.json")
    manifest: dict[str, Json] = {
        "runtime_identity": runtime_identity(),
        "request": record(asdict(execution_request())),
        "selection": [{"task_id": task_id}],
    }
    return run_selected_task(root, root / "selected-descriptor.json", 1, task, manifest)


def synthetic_response(
    model: SolidEarthNumericalModel,
    periods: dict[int, np.ndarray],
    path: Path,
    format_name: bool,
    save_result: bool = True,
) -> None:
    """
    Produces valid structural arrays while respecting the numerical no-publication boundary.
    """

    del path, format_name
    assert save_result is False
    model.love_numbers = {
        part: {degree: np.zeros((len(samples), 3, 3)) for degree, samples in periods.items()}
        for part in ("real", "imag")
    }
    model.love_number_partials = {"real": {}, "imag": {}}


def test_resident_response_and_stream_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Publishes a fresh response without reloading it; independent audits detect later corruption.
    """

    study = prepare_study(study_recipe(tmp_path), tmp_path / "study")
    monkeypatch.setattr(SolidEarthNumericalModel, "compute_love_numbers", synthetic_response)
    completion = run_prepared_task(study.root, study.task_ids[0])
    completion_record = object_record(completion)
    source = completion_record["model"]
    assert isinstance(source, dict) and isinstance(source["path"], str)
    model_path = study.root / source["path"]
    assert source["sha256"] == file_hash(model_path)
    assert source["size_bytes"] == model_path.stat().st_size
    assert verify_completion(study.root, study.task_ids[0]).task_id == study.task_ids[0]
    model_path.write_bytes(model_path.read_bytes() + b" ")
    assert study_progress(study.root)["assurance"] == (
        "operational markers only; scientific content has not been verified"
    )

    with pytest.raises(ValueError, match="hash or size"):

        verify_completion(study.root, study.task_ids[0])


def test_streamed_json_preserves_legacy_bytes(tmp_path: Path) -> None:
    """
    Keeps the existing JSON serializer byte contract and refuses a second publisher.
    """

    study = prepare_study(study_recipe(tmp_path), tmp_path / "study")
    model = load_solid_earth_numerical_model(study.task_ids[0], study.root / "models")
    model.save(tmp_path / "legacy")
    destination = tmp_path / "new" / f"{model.name}.json"
    receipt = write_numerical_model(model, destination, tmp_path)
    assert destination.read_bytes() == (tmp_path / "legacy" / destination.name).read_bytes()
    assert receipt.sha256 == file_hash(destination)

    with pytest.raises(FileExistsError):

        write_numerical_model(model, destination, tmp_path)

    assert not list(destination.parent.glob("*.tmp"))


def test_failed_publication_never_appears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Cleans temporary bytes when final publication fails, leaving no accepted result.
    """

    study = prepare_study(study_recipe(tmp_path), tmp_path / "study")
    model = load_solid_earth_numerical_model(study.task_ids[0], study.root / "models")
    destination = tmp_path / "new" / f"{model.name}.json"

    def fail_link(unused_source: Path, unused_destination: Path) -> None:
        """
        Injects a final publication failure after the complete temporary write.
        """

        raise OSError("Injected publication failure.")

    monkeypatch.setattr("symbolic_base_models.publication.os.link", fail_link)

    with pytest.raises(OSError, match="Injected publication"):

        write_numerical_model(model, destination, tmp_path)

    assert not destination.exists()
    assert not list(destination.parent.iterdir())


def test_coordinator_reuses_control_only_within_operation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Certifies a shared control once per operation, then performs a fresh independent audit.
    """

    study = prepare_study(study_recipe(tmp_path), tmp_path / "study")
    monkeypatch.setattr(SolidEarthNumericalModel, "compute_love_numbers", synthetic_response)

    for task_id in study.task_ids:

        run_prepared_task(study.root, task_id)

    original = collections.read_verified_object
    consumed: list[str] = []

    def observed(reference: collections.FileRef, root: Path) -> dict[str, collections.Json]:
        """
        Counts saved response decoding without replacing validation behavior.
        """

        if reference.role == "completed numerical model":

            consumed.append(reference.path)

        return original(reference, root)

    monkeypatch.setattr(collections, "read_verified_object", observed)
    verifier = CompletionVerifier(study.root)
    verifier.verify(study.task_ids[0])
    verifier.verify(study.task_ids[1])
    assert len(consumed) == 2
    verify_completion(study.root, study.task_ids[0])
    assert len(consumed) == 3
    consumed.clear()
    finalize_study(study.root)
    assert len(consumed) == 2
    consumed.clear()
    assert frozen_studies.run_study(study, execution_request()).state == "completed"
    assert len(consumed) == 2

    with pytest.raises(ValueError, match="another study root"):

        collections.reduce_collection(
            study.root, verification=CompletionVerifier(tmp_path / "other")
        )


@pytest.mark.parametrize(
    "mutation",
    ["runtime", "root", "recipe", "task", "diagnostics", "request_field", "request_type"],
)
def test_frozen_descriptor_rejects_wrong_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """
    Rejects scientifically unrelated selections before entering task ownership or computation.
    """

    study = prepare_study(study_recipe(tmp_path), tmp_path / "study")
    row = {
        "task_id": study.task_ids[0],
        "task_record": asdict(
            file_ref(study.root / "tasks" / f"{study.task_ids[0]}.json", study.root, "task")
        ),
    }
    request = {"schema": "study.execution/v1", **asdict(execution_request())}
    metadata = {
        "schema": "alna.execution/v2",
        "entrypoint": "alna.frozen_studies:run_frozen_task",
        "bundle_sha256": "0" * 64,
        "root": str(study.root),
        "execution_directory": str(study.root / "attempts" / "executions" / "selected"),
        "recipe_sha256": study.recipe_sha256,
        "runtime_sha256": digest({}),
        "request": request,
    }
    monkeypatch.setattr(frozen_studies, "runtime_identity", dict)
    monkeypatch.setattr(frozen_studies, "source_files", lambda *unused_args, **unused_kwargs: ())

    def forbidden(*unused_args: object) -> Path:
        """
        Makes an accidentally accepted negative descriptor fail the test immediately.
        """

        raise AssertionError("Invalid descriptor entered the task lifecycle.")

    monkeypatch.setattr(frozen_studies, "run_selected_task", forbidden)

    if mutation == "runtime":

        metadata["runtime_sha256"] = "0" * 64

    elif mutation == "root":

        metadata["root"] = str(tmp_path / "another-study")

    elif mutation == "recipe":

        metadata["recipe_sha256"] = "0" * 64

    elif mutation == "task":

        row["task_id"] = study.task_ids[1]

    elif mutation == "diagnostics":

        row["save_intermediates"] = False

    elif mutation == "request_field":

        request["unexpected"] = True

    else:

        request["workers"] = "1"

    with pytest.raises(ValueError):

        frozen_studies.run_frozen_task(IndexedRecord(1, 1, metadata, row, "0" * 64))
