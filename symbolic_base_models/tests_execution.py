"""
Exercises shared array scripts with real shells and mocked scheduler calls.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from symbolic_base_models import execution


def test_array_exports_configured_thread_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Preserves configured backend limits for workers without hardcoded single-thread exports.
    """

    context, resources = array_fixture(tmp_path)
    names = tuple(execution.numerical_thread_environment())

    for name in names:

        monkeypatch.setenv(name, "3")

    script = execution.render_array(context, ("python", "worker", "1"), 2, resources)
    assert all(f"export {name}=3" in script for name in names)


def test_worker_threads_reject_invalid_inherited_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Fails malformed limits at the execution boundary instead of rendering unsafe scheduler text.
    """

    monkeypatch.setenv("OMP_NUM_THREADS", "2; touch unexpected")

    with pytest.raises(ValueError, match="positive integer"):

        execution.numerical_thread_environment()


def array_fixture(
    tmp_path: Path,
) -> tuple[execution.ExecutionContext, execution.ArrayResources]:
    """
    Creates an independent fake cluster workspace containing spaces.
    """

    workspace = tmp_path / "workspace with spaces"
    binary = workspace / "workspace_venv" / "bin"
    binary.mkdir(parents=True)
    (binary / "python").write_text("#!/bin/bash\n", encoding="utf-8")
    (binary / "activate").write_text("export ARRAY_ACTIVATED=yes\n", encoding="utf-8")
    workdir = workspace / "library with spaces"
    workdir.mkdir()
    context = execution.ExecutionContext(
        workspace, workdir, workspace / "logs with spaces", None, "study"
    )
    resources = execution.ArrayResources("account", "partition", "01:00:00", "4G", 2, 3)
    return context, resources


@pytest.mark.parametrize("python_module", [None, "python/3.12 with spaces"])
def test_array_shell_quoting_and_environment(tmp_path: Path, python_module: str | None) -> None:
    """
    Expands only the selected index, preserving hostile literal arguments and explicit modules.
    """

    context, resources = array_fixture(tmp_path)
    context = replace(context, python_module=python_module)
    output = tmp_path / "arguments.json"
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json, os, pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps([sys.argv[2:], os.getcwd(), "
        "os.environ.get('ARRAY_ACTIVATED'), os.environ.get('ARRAY_MODULE')]))\n",
        encoding="utf-8",
    )
    arguments = (
        "a name with spaces",
        "$(touch unexpected)",
        "${SLURM_ARRAY_TASK_ID}",
        "'quoted'",
    )
    argv = (str(Path(sys.executable)), str(worker), str(output), "index", *arguments)
    script = execution.render_array(context, argv, 3, resources)
    script = 'module() { export ARRAY_MODULE="$2"; }\n' + script
    completed = subprocess.run(
        ["bash"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "SLURM_ARRAY_TASK_ID": "7"},
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(output.read_text()) == [
        ["7", *arguments],
        str(context.workdir),
        "yes",
        python_module,
    ]
    assert not (context.workdir / "unexpected").exists()
    output.unlink()
    missing = subprocess.run(
        ["bash"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
        env={key: value for key, value in os.environ.items() if key != "SLURM_ARRAY_TASK_ID"},
    )
    assert missing.returncode != 0
    assert not output.exists()


def test_concurrent_private_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keeps concurrent submissions isolated and forwards resources and waited status.
    """

    _, resources = array_fixture(tmp_path)
    scheduler = Mock(return_value=subprocess.CompletedProcess([], 0, "submitted", "diagnostics"))
    monkeypatch.setattr(execution.subprocess, "run", scheduler)

    with ThreadPoolExecutor(max_workers=2) as pool:

        results = tuple(
            pool.map(
                lambda script: execution.submit_array(script, 4, resources, True),
                ("first", "second"),
            )
        )

    assert {call.kwargs["input"] for call in scheduler.call_args_list} == {
        "first",
        "second",
    }
    assert all(
        result == execution.Submission("submitted", "diagnostics", True) for result in results
    )
    command = scheduler.call_args.args[0]
    assert command == [
        "sbatch",
        "--array=1-4%3",
        "--account=account",
        "--partition=partition",
        "--wait",
    ]
    assert scheduler.call_args.kwargs["check"] is True
    scheduler.side_effect = subprocess.CalledProcessError(1, command)

    with pytest.raises(subprocess.CalledProcessError):

        execution.submit_array("failed", 4, resources, True)


def test_interpreter_and_malformed_arrays(tmp_path: Path) -> None:
    """
    Rejects alternate interpreters, invalid selections and directive injection.
    """

    context, resources = array_fixture(tmp_path)
    assert execution.workspace_python(context.workspace).parent.name == "bin"

    with pytest.raises(ValueError, match="workspace_venv"):

        execution.workspace_python(context.workspace, tmp_path / "alternate")

    with pytest.raises(FileNotFoundError, match="bootstrap"):

        execution.workspace_python(tmp_path / "missing")

    with pytest.raises(ValueError, match="position"):

        execution.render_array(context, ("worker",), 1, resources)

    with pytest.raises(ValueError, match="control"):

        execution.render_array(
            replace(context, job_name="study\n#SBATCH --bad"), ("worker",), 0, resources
        )

    with pytest.raises(ValueError):

        replace(resources, max_running=0)

    with pytest.raises(ValueError):

        execution.submit_array("script", 0, resources)


def local_record() -> dict[str, object]:
    """
    Provides an explicit local execution record with no scheduler assumptions.
    """

    return {
        "schema": "study.execution/v1",
        "backend": "serial",
        "workers": 1,
        "max_running": None,
        "account": None,
        "partition": None,
        "walltime": None,
        "memory": None,
        "cpus_per_task": 1,
        "python_module": None,
        "dry_run": False,
        "export_script": None,
        "wait": True,
        "measure_resources": False,
        "batches": None,
    }


def test_execution_request_decoding() -> None:
    """
    Validates both workflows without supplying scientific batch defaults.
    """

    record = local_record()
    assert execution.ExecutionRequest.from_record(record, load=False).workers == 1
    record.update(
        backend="parallel",
        workers=3,
        batches={"harmonic_width": 8, "frequency_width": 16, "time_width": 4},
    )
    assert execution.ExecutionRequest.from_record(record, load=True).batches == (
        8,
        16,
        4,
    )
    record.update(
        backend="slurm",
        workers=1,
        max_running=4,
        account="account",
        walltime="01:00:00",
        memory="4G",
    )
    assert execution.ExecutionRequest.from_record(record, load=True).max_running == 4


@pytest.mark.parametrize(
    "field,value",
    [
        ("workers", True),
        ("workers", 0),
        ("backend", "other"),
        ("wait", False),
        ("account", "account"),
        ("python_module", "python\nmalicious"),
        ("dry_run", 1),
        ("extra", None),
        ("batches", {}),
    ],
)
def test_rejected_execution_records(field: str, value: object) -> None:
    """
    Rejects malformed and inappropriate local fields at decoding time.
    """

    record = local_record()
    record[field] = value

    with pytest.raises(ValueError):

        execution.ExecutionRequest.from_record(record, load=False)


@pytest.mark.parametrize("stdout", ["Submitted batch job 123\n", "123;cluster\n"])
def test_array_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    """
    Forwards successful-array dependencies and rejects invalid job identifiers.
    """

    _, resources = array_fixture(tmp_path)
    scheduler = Mock(return_value=subprocess.CompletedProcess([], 0, stdout, ""))
    monkeypatch.setattr(execution.subprocess, "run", scheduler)
    submission = execution.submit_array("script", 2, resources, afterok="100")
    assert submission.job_id == "123"
    assert "--dependency=afterok:100" in scheduler.call_args.args[0]
    assert "--kill-on-invalid-dep=yes" in scheduler.call_args.args[0]

    with pytest.raises(ValueError, match="numeric scheduler"):

        execution.submit_array("script", 2, resources, afterok="100,afterany:200")

    with pytest.raises(ValueError, match="no job ID"):

        _ = execution.Submission("unexpected", "", False).job_id
