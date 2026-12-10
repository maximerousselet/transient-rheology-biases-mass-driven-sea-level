"""
Shares workspace interpreter selection and isolated SLURM array execution.
"""

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, fields
from os import environ
from pathlib import Path
from re import fullmatch, search
from shlex import quote

__all__ = [
    "ExecutionControls",
    "ExecutionRequest",
    "positive_count",
    "optional_count",
    "scheduler_text",
    "optional_text",
    "boolean_flag",
    "ExecutionContext",
    "ArrayResources",
    "Submission",
    "workspace_python",
    "render_array",
    "resources_for",
    "submit_array",
    "numerical_thread_environment",
]


def numerical_thread_environment() -> dict[str, str]:
    """
    Preserves configured backend limits for workers, with standalone single-thread defaults.
    """

    names = (
        "OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS "
        "VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS"
    ).split()
    result = {name: environ.get(name, "1") for name in names}

    for name, value in result.items():

        if not value.isascii() or not value.isdecimal() or int(value) < 1:

            raise ValueError(f"{name} must be a positive integer.")

    return result


@dataclass(frozen=True)
class ExecutionContext:
    """
    Identifies target-machine paths and explicit environment setup for an array.
    """

    workspace: Path
    workdir: Path
    logs: Path
    python_module: str | None
    job_name: str


@dataclass(frozen=True)
class ArrayResources:
    """
    Holds scheduler resources independently of scientific task identity.
    """

    account: str
    partition: str | None
    walltime: str
    memory: str
    cpus_per_task: int
    max_running: int

    def __post_init__(self) -> None:
        """
        Rejects invalid counts and scheduler directive injection before rendering.
        """

        for value in (self.cpus_per_task, self.max_running):

            if not isinstance(value, int) or isinstance(value, bool) or value < 1:

                raise ValueError("Array CPU count and concurrency must be positive integers.")

        for value in (self.account, self.partition, self.walltime, self.memory):

            if value is not None and any(ord(character) < 32 for character in value):

                raise ValueError("Scheduler fields must not contain control characters.")


@dataclass(frozen=True)
class Submission:
    """
    Records scheduler output without claiming numerical completion.
    """

    stdout: str
    stderr: str
    waited: bool

    @property
    def job_id(self) -> str:
        """
        Extracts a scheduler job ID for a dependent submission.
        """

        match = search(r"(?:Submitted batch job )?([0-9]+)(?:;[^\s]+)?\s*$", self.stdout)

        if match is None:

            raise ValueError(f"Scheduler output has no job ID: {self.stdout!r}.")

        return match.group(1)


def workspace_python(workspace: Path, venv: Path | None = None) -> Path:
    """
    Requires the target workspace environment, preserving its interpreter symlink path.
    """

    expected = workspace.resolve() / "workspace_venv"

    if venv is not None and venv.resolve() != expected.resolve():

        raise ValueError("Jobs must use this workspace's workspace_venv environment.")

    python = expected / "bin" / "python"

    if not python.is_file():

        raise FileNotFoundError(
            f"Missing workspace interpreter: {python}. Run scripts/bootstrap.sh."
        )

    return python


def render_array(
    context: ExecutionContext,
    worker_argv: tuple[str, ...],
    task_index_position: int,
    resources: ArrayResources,
) -> str:
    """
    Renders a quoted worker command with exactly one scheduler index substitution.
    """

    if not 0 <= task_index_position < len(worker_argv):

        raise ValueError("The task index position must identify a worker argument.")

    for value in (context.job_name, context.python_module, str(context.logs)):

        if value is not None and any(ord(character) < 32 for character in value):

            raise ValueError("Array context fields must not contain control characters.")

    python = workspace_python(context.workspace)
    logs = context.logs.resolve()
    module = f"module load {quote(context.python_module)}\n" if context.python_module else ""
    command = " ".join(
        '"${SLURM_ARRAY_TASK_ID}"' if index == task_index_position else quote(argument)
        for index, argument in enumerate(worker_argv)
    )
    exports = "\n".join(
        f"export {name}={quote(value)}" for name, value in numerical_thread_environment().items()
    )
    return f"""#!/bin/bash

#SBATCH --job-name={quote(context.job_name)}
#SBATCH --time={resources.walltime}
#SBATCH --mem={resources.memory}
#SBATCH --cpus-per-task={resources.cpus_per_task}
#SBATCH --output={quote(str(logs / "slurm_%A_%a.out"))}
#SBATCH --error={quote(str(logs / "slurm_%A_%a.err"))}

set -euo pipefail

echo "Job started on: $(hostname)"
echo "SLURM_JOB_ID=${{SLURM_JOB_ID:-unset}}"
echo "SLURM_ARRAY_TASK_ID=${{SLURM_ARRAY_TASK_ID:-unset}}"

if [ -z "${{SLURM_ARRAY_TASK_ID:-}}" ]; then
    echo "This script must be submitted as a Slurm job array."
    echo "Expected SLURM_ARRAY_TASK_ID to be set."
    exit 1
fi

mkdir -p {quote(str(logs))}
cd {quote(str(context.workdir.resolve()))}

{module}source {quote(str(python.parent / "activate"))}

{exports}

{command}

echo "Job finished."
"""


def submit_array(
    script: str,
    task_count: int,
    resources: ArrayResources,
    wait: bool = False,
    *,
    afterok: str | None = None,
) -> Submission:
    """
    Submits private script bytes through stdin and propagates scheduler failure.
    """

    if not isinstance(task_count, int) or isinstance(task_count, bool) or task_count < 1:

        raise ValueError("An array requires a positive integer task count.")

    command = ["sbatch", f"--array=1-{task_count}%{resources.max_running}"]

    for option, value in (
        ("account", resources.account),
        ("partition", resources.partition),
    ):

        if value:

            command.append(f"--{option}={value}")

    if afterok is not None:

        if fullmatch(r"[0-9]+", afterok) is None:

            raise ValueError("Dependency must be a numeric scheduler job ID.")

        command.extend((f"--dependency=afterok:{afterok}", "--kill-on-invalid-dep=yes"))

    if wait:

        command.append("--wait")

    result = subprocess.run(command, input=script, text=True, capture_output=True, check=True)
    return Submission(result.stdout, result.stderr, wait)


@dataclass(frozen=True)
class ExecutionControls:
    """
    Holds backend-independent study controls, with ordered harmonic/frequency/time widths.
    """

    backend: str
    workers: int
    cpus_per_task: int
    dry_run: bool
    wait: bool
    measure_resources: bool
    batches: tuple[int, int, int] | None


@dataclass(frozen=True)
class ExecutionRequest(ExecutionControls):
    """
    Adds nullable scheduler settings to the backend-independent execution controls.
    """

    max_running: int | None
    account: str | None
    partition: str | None
    walltime: str | None
    memory: str | None
    python_module: str | None
    export_script: str | None

    def __post_init__(self) -> None:
        """
        Enforces the frozen local/cluster execution contract without scientific defaults.
        """

        positive_count(self.workers)
        positive_count(self.cpus_per_task)

        for flag in (self.dry_run, self.wait, self.measure_resources):

            if not isinstance(flag, bool):

                raise ValueError("Execution flags must be booleans.")

        for value in (
            self.account,
            self.partition,
            self.walltime,
            self.memory,
            self.python_module,
            self.export_script,
        ):

            if value is not None:

                scheduler_text(value)

        if self.batches is not None:

            if len(self.batches) != 3:

                raise ValueError("Execution requires exactly three batch widths.")

            for width in self.batches:

                positive_count(width)

        self.validate_backend()

    def validate_backend(self) -> None:
        """
        Applies scheduler requirements and rejects scheduler settings on local workers.
        """

        if self.backend == "slurm":

            positive_count(self.max_running)

            if self.workers != 1 or self.account is None:

                raise ValueError("SLURM requires workers=1 and an explicit account.")

            if (
                self.walltime is None
                or fullmatch(r"[0-9]{2}:[0-5][0-9]:[0-5][0-9]", self.walltime) is None
            ):

                raise ValueError("SLURM walltime must use HH:MM:SS.")

            if self.memory is None or fullmatch(r"[1-9][0-9]*[MG]", self.memory) is None:

                raise ValueError("SLURM memory must use a positive integer followed by M or G.")

        elif self.backend in ("serial", "parallel"):

            if self.backend == "serial" and self.workers != 1:

                raise ValueError("Serial execution requires one worker.")

            if (
                any(
                    value is not None
                    for value in (
                        self.max_running,
                        self.account,
                        self.partition,
                        self.walltime,
                        self.memory,
                        self.python_module,
                        self.export_script,
                    )
                )
                or not self.wait
                or self.cpus_per_task != 1
            ):

                raise ValueError("Local execution requires wait, one CPU and no scheduler fields.")

        else:

            raise ValueError("Execution backend must be serial, parallel or slurm.")

    @classmethod
    def from_record(cls, record: Mapping[str, object], *, load: bool) -> "ExecutionRequest":
        """
        Decodes exactly the execution/v1 fields, rejecting missing or unknown keys.
        """

        if set(record) != {"schema", *(field.name for field in fields(cls))}:

            raise ValueError("Execution record has missing or unknown fields.")

        if record["schema"] != "study.execution/v1":

            raise ValueError("Unsupported execution schema.")

        widths = record["batches"]
        batches = None

        if load:

            if not isinstance(widths, dict) or set(widths) != {
                "harmonic_width",
                "frequency_width",
                "time_width",
            }:

                raise ValueError("Load execution requires exactly three named batch widths.")

            batches = (
                positive_count(widths["harmonic_width"]),
                positive_count(widths["frequency_width"]),
                positive_count(widths["time_width"]),
            )

        elif widths is not None:

            raise ValueError("ALNA execution requires batches=null.")

        return cls(
            backend=scheduler_text(record["backend"]),
            workers=positive_count(record["workers"]),
            max_running=optional_count(record["max_running"]),
            account=optional_text(record["account"]),
            partition=optional_text(record["partition"]),
            walltime=optional_text(record["walltime"]),
            memory=optional_text(record["memory"]),
            cpus_per_task=positive_count(record["cpus_per_task"]),
            python_module=optional_text(record["python_module"]),
            dry_run=boolean_flag(record["dry_run"]),
            export_script=optional_text(record["export_script"]),
            wait=boolean_flag(record["wait"]),
            measure_resources=boolean_flag(record["measure_resources"]),
            batches=batches,
        )


def positive_count(value: object) -> int:
    """
    Validates integral execution counts without accepting booleans.
    """

    if not isinstance(value, int) or isinstance(value, bool) or value < 1:

        raise ValueError("Execution counts must be positive integers.")

    return value


def optional_count(value: object) -> int | None:
    """
    Decodes a nullable positive execution count.
    """

    return None if value is None else positive_count(value)


def scheduler_text(value: object) -> str:
    """
    Rejects blank strings and control characters at the external boundary.
    """

    if (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):

        raise ValueError("Execution text must be nonblank and contain no control characters.")

    return value


def optional_text(value: object) -> str | None:
    """
    Decodes a nullable execution string.
    """

    return None if value is None else scheduler_text(value)


def boolean_flag(value: object) -> bool:
    """
    Requires a JSON boolean rather than truthiness coercion.
    """

    if not isinstance(value, bool):

        raise ValueError("Execution flags must be booleans.")

    return value


def resources_for(request: ExecutionRequest) -> ArrayResources:
    """
    Derives renderer resources from the shared validated execution controls.
    """

    return ArrayResources(
        request.account or "",
        request.partition,
        request.walltime or "",
        request.memory or "",
        request.cpus_per_task,
        request.max_running or 1,
    )
