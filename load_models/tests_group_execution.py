"""
Checks combined scheduler submission across independently frozen load studies.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from tests_studies import identity_kernel, local_request, preparation_recipe, slurm_request

from load_models import execution_spec, frozen_studies, studies, study_execution, worker_inputs
from symbolic_base_models.indexed_records import read_record


@pytest.mark.parametrize("backend", ["serial", "parallel", "slurm"])
def test_frozen_group_uses_one_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """
    Keeps all selected studies under one immutable dispatch and concurrency policy.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    prepared = tuple(
        studies.prepare_study(replace(recipe, frederikse=(history,)), tmp_path / history)
        for history in ("min", "max")
    )
    request = (
        replace(slurm_request(), wait=False)
        if backend == "slurm"
        else replace(local_request(), backend=backend, workers=1 if backend == "serial" else 2)
    )
    bundle, header = tmp_path / "runtime.zip", tmp_path / "header.json"
    count = sum(len(study.task_ids) for study in prepared)
    writer = Mock(return_value=(bundle, header, count))
    dispatcher = Mock()
    completed = Mock(
        return_value=study_execution.StudyStatus("fixture", "fixture", "completed", (), (), (), {})
    )
    monkeypatch.setattr(frozen_studies, "write_frozen_execution", writer)
    monkeypatch.setattr(frozen_studies, "dispatch_workers", dispatcher)
    monkeypatch.setattr(study_execution, "study_status", completed)
    frozen_studies.run_studies(prepared, request)
    writer.assert_called_once_with(
        prepared, request, tuple(study.task_ids for study in prepared), ()
    )
    dispatcher.assert_called_once_with(bundle, header, count, request, prepared[0].root / "logs")


@pytest.mark.parametrize(
    "mutation", ["none", "runtime", "entrypoint", "task", "recipe", "policy", "request"]
)
def test_frozen_load_selection_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """
    Selects one bound task without reopening unrelated study or group inventories.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    study = studies.prepare_study(recipe, tmp_path / "study")
    certificate_path = tmp_path / "certificate.json"
    certificate_path.write_text("{}")
    monkeypatch.setattr(
        frozen_studies,
        "prepare_worker_inputs",
        Mock(return_value=worker_inputs.certificate_source(certificate_path)),
    )
    _, header, count = frozen_studies.write_frozen_execution(
        (study,), slurm_request(), (study.task_ids,)
    )
    selected = read_record(header, count)
    monkeypatch.setattr(frozen_studies, "source_files", Mock(return_value=(tmp_path / "code.py",)))

    if mutation == "runtime":

        selected.metadata["runtime_sha256"] = "0" * 64

    elif mutation == "entrypoint":

        selected.metadata["entrypoint"] = "load_models.frozen_studies:selected_task"

    elif mutation in ("task", "recipe"):

        selected.payload["task_id" if mutation == "task" else "recipe_sha256"] = "wrong"

    elif mutation == "policy":

        selected.payload["ocean_mean_trends_only"] = not selected.payload["ocean_mean_trends_only"]

    elif mutation == "request":

        request = selected.metadata["request"]
        assert isinstance(request, dict)
        request["dry_run"] = True

    for task_id in study.task_ids[:-1]:

        (study.root / "tasks" / f"{task_id}.json").unlink()

    monkeypatch.setattr(
        study_execution, "task_spec", Mock(side_effect=AssertionError("Task scan."))
    )

    if mutation == "none":

        root, spec, request, _ = frozen_studies.selected_task(selected)
        assert root == study.root and spec.task_id == study.task_ids[-1]
        assert request == slurm_request()

    else:

        with pytest.raises(ValueError):

            frozen_studies.selected_task(selected)


def test_inline_specification_arrays_reject_external_and_trailing_bytes() -> None:
    """
    Keeps descriptor decoding self-contained and rejects damaged inline array envelopes.
    """

    values = np.array([0.0, -0.0, np.inf], dtype=np.float64)
    encoded = execution_spec.encode_array(values)
    restored = execution_spec.decode_array(encoded)
    assert restored.dtype == values.dtype and restored.tobytes() == values.tobytes()

    for damaged in ("sidecar.npy", encoded + "!", execution_spec.PREFIX + "AAAA"):

        with pytest.raises((ValueError, EOFError)):

            execution_spec.decode_array(damaged)
