"""
Composes study parsers, read-only previews and execution controls for workspace commands.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from alna import frozen_studies as frozen_alna
from alna import studies as alna_studies
from load_models import frozen_studies as frozen_load
from load_models import studies as load_studies
from load_models.contracts import BatchPolicy
from load_models.study_execution import ocean_mean_exports
from load_models.study_execution import study_progress as load_progress
from load_models.study_records import atomic_json
from symbolic_base_models import output_directory, validate_output_directory
from symbolic_base_models.execution import (
    ArrayResources,
    ExecutionContext,
    ExecutionRequest,
    numerical_thread_environment,
    render_array,
    workspace_python,
)
from symbolic_base_models.frozen_execution import worker_command
from symbolic_base_models.indexed_records import read_record

WORKSPACE = Path(__file__).resolve().parents[1]


def positive_index(value: str) -> int:
    """
    Rejects invalid worker indexes before opening an execution manifest.
    """

    index = int(value)

    if index < 1:

        raise argparse.ArgumentTypeError("Task index must be a positive one-based integer.")

    return index


def parser_for(load: bool) -> argparse.ArgumentParser:
    """
    Defines the frozen verbs without accepting legacy scientific argument passthrough.
    """

    parser = argparse.ArgumentParser(description="Prepare, execute and inspect a named study.")
    verbs = parser.add_subparsers(dest="verb", required=True)

    for verb in ("prepare", "run"):

        command = verbs.add_parser(verb)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output-root", type=Path)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--venv", type=Path)

        if load:

            command.add_argument("--ocean-mean-trends-only", action="store_true", default=None)

        if verb == "run":

            command.add_argument(
                "--backend", choices=("serial", "parallel", "slurm"), default="serial"
            )
            command.add_argument("--workers", type=int)
            command.add_argument("--max-running", type=int)
            command.add_argument("--cpus-per-task", type=int, default=1)

            for option in ("account", "partition", "walltime", "memory", "python-module"):

                command.add_argument(f"--{option}")

            command.add_argument("--export-script", type=Path)
            command.add_argument("--wait", action="store_true", default=None)
            command.add_argument("--measure-resources", action="store_true")

            if load:

                for width in ("harmonic", "frequency", "time"):

                    command.add_argument(
                        f"--{width}-width",
                        type=int,
                        required=width != "frequency",
                        default=BatchPolicy().frequency_width if width == "frequency" else None,
                    )

    status = verbs.add_parser("status")
    status.add_argument("--study-root", type=Path, required=True)
    status.add_argument(
        "--progress",
        action="store_true",
        help="Read operational markers without scientific verification.",
    )
    worker = verbs.add_parser("worker")
    worker.add_argument("--study-root", type=Path, required=True)
    worker.add_argument(
        "--execution-manifest", type=Path, required=True, help="Indexed frozen descriptor header."
    )
    worker.add_argument("--task-index", type=positive_index, required=True)
    return parser


def execution_request(args: argparse.Namespace, load: bool) -> ExecutionRequest:
    """
    Forwards explicit execution settings to the library-owned validator.
    """

    if (args.backend == "parallel") != (args.workers is not None):

        raise ValueError("--workers is required only for the parallel backend.")

    return ExecutionRequest(
        backend=args.backend,
        workers=args.workers if args.workers is not None else 1,
        cpus_per_task=args.cpus_per_task,
        dry_run=args.dry_run,
        wait=args.backend != "slurm" or bool(args.wait),
        measure_resources=args.measure_resources,
        batches=(args.harmonic_width, args.frequency_width, args.time_width) if load else None,
        max_running=args.max_running,
        account=args.account,
        partition=args.partition,
        walltime=args.walltime,
        memory=args.memory,
        python_module=args.python_module,
        export_script=str(args.export_script.resolve()) if args.export_script else None,
    )


def print_record(value: object) -> None:
    """
    Prints machine-readable inventory, paths and status without truncating tasks.
    """

    print(json.dumps(value, indent=2, default=str, allow_nan=False))


def status_code(status: alna_studies.StudyStatus | load_studies.StudyStatus) -> int:
    """
    Distinguishes failed attempts, unfinished dependencies and verified completion.
    """

    print_record(asdict(status))

    if any(task["state"] in ("failed", "interrupted") for task in status.tasks):

        return 1

    return 0 if status.state == "completed" and not status.pending_errors else 3


def preview_script(root: Path, count: int, request: ExecutionRequest, load: bool) -> None:
    """
    Renders an explicitly requested scheduler preview without preparing a study or submitting.
    """

    if request.backend != "slurm":

        return

    del load
    command = worker_command(
        root / "attempts" / "runtimes" / f"runtime-{'0' * 64}.zip",
        root / "attempts" / "executions" / f"header-{'0' * 64}.json",
        "1",
    )
    script = render_array(
        ExecutionContext(WORKSPACE, WORKSPACE, root / "logs", request.python_module, root.name),
        command,
        len(command) - 1,
        ArrayResources(
            account=request.account or "",
            partition=request.partition,
            walltime=request.walltime or "",
            memory=request.memory or "",
            cpus_per_task=request.cpus_per_task,
            max_running=request.max_running or 1,
        ),
    )
    print_record(
        {
            "array": f"1-{count}%{request.max_running}",
            "script": script,
            "notice": "Preview only; target-bound execution manifest is not prepared.",
        }
    )

    if request.export_script is not None:

        Path(request.export_script).write_text(script, encoding="utf-8")


def study_root(name: str, args: argparse.Namespace, load: bool) -> Path:
    """
    Resolves the exact named destination or explicit external study root.
    """

    library = "load_models" if load else "alna"
    category = "studies" if load else "solid_earth_numerical_models"
    root = args.output_root or output_directory(library) / category / name
    validate_output_directory(root, library)
    return root.resolve()


def execute_alna(args: argparse.Namespace, request: ExecutionRequest | None) -> int:
    """
    Composes public producer APIs while retaining all scientific work in ALNA.
    """

    recipe = alna_studies.read_recipe(args.config.resolve())
    plan = alna_studies.plan_study(recipe)
    root = study_root(recipe.study, args, False)
    print_record(
        {
            "destination": str(root),
            "plan": asdict(plan),
            "task_count": plan.task_count,
            "execution": asdict(request) if request else None,
        }
    )

    if args.dry_run:

        if request is not None:

            preview_script(root, plan.task_count, request, False)

        return 0

    study = alna_studies.prepare_study(recipe, root)

    if request is None:

        print_record({"state": "prepared", "task_count": plan.task_count})
        return 0

    status = frozen_alna.run_study(study, request)
    return execution_result(status, request)


def prepare_export_policy(root: Path, scalar: bool | None) -> None:
    """
    Pins an explicit workflow export request without changing an existing study's policy.
    """

    if scalar is None:

        return

    saved = ocean_mean_exports(root)

    if scalar != saved and (
        (root / "study.json").exists() or (root / "export-policy.json").exists()
    ):

        raise ValueError("Existing study has a different immutable export policy.")

    if scalar:

        atomic_json(
            root / "export-policy.json",
            {"schema": "load.export-policy/v1", "ocean_mean_trends_only": True},
        )


def execute_load(args: argparse.Namespace, request: ExecutionRequest | None) -> int:
    """
    Composes public consumer APIs and refuses pending producer dependencies.
    """

    recipe = load_studies.read_recipe(args.config.resolve())
    plan = load_studies.plan_study(recipe)
    root = study_root(recipe.study, args, True)

    if (args.ocean_mean_trends_only or ocean_mean_exports(root)) and any(
        selection.mode != "trend" for selection in recipe.product_modes
    ):

        raise ValueError("Scalar exports require a trend-only study.")
    print_record(
        {
            "destination": str(root),
            "plan": asdict(plan),
            "task_count": plan.task_count,
            "execution": asdict(request) if request else None,
        }
    )

    if plan.pending_errors:

        return 3

    if args.dry_run:

        if request is not None:

            preview_script(root, plan.task_count, request, True)

        return 0

    prepare_export_policy(root, args.ocean_mean_trends_only)
    study = load_studies.prepare_study(recipe, root)

    if request is None:

        print_record({"state": "prepared", "task_count": plan.task_count})
        return 0

    return execution_result(frozen_load.run_studies((study,), request)[0], request)


def execution_result(
    status: alna_studies.StudyStatus | load_studies.StudyStatus, request: ExecutionRequest
) -> int:
    """
    Reports submission acceptance separately from numerical completion.
    """

    if request.backend == "slurm" and not request.wait and status.state != "completed":

        print_record({"state": "submitted/pending", "status": asdict(status)})
        return 0

    return status_code(status)


def dispatch(args: argparse.Namespace, load: bool) -> int:
    """
    Routes explicit verbs and validates controls before writing any prepared inputs.
    """

    if args.verb == "status":

        if args.progress:

            progress = (
                load_progress(args.study_root.resolve())
                if load
                else alna_studies.study_progress(args.study_root.resolve())
            )
            print_record(progress)
            return 0

        status = (
            load_studies.study_status(args.study_root.resolve())
            if load
            else alna_studies.study_status(args.study_root.resolve(), read_only=True)
        )
        return status_code(status)

    if args.verb == "worker":

        header = args.execution_manifest.resolve()

        if not header.name.startswith("header-"):

            raise ValueError("Named workers require an indexed frozen execution descriptor.")

        selected = read_record(header, args.task_index)
        bound_root = selected.payload.get("root") if load else selected.metadata.get("root")
        bundle_digest = selected.metadata.get("bundle_sha256")

        if bound_root != str(args.study_root.resolve()) or not isinstance(bundle_digest, str):

            raise ValueError("Indexed worker descriptor has a different study/runtime binding.")

        bundle = header.parents[2] / "runtimes" / f"runtime-{bundle_digest}.zip"
        subprocess.run(
            worker_command(bundle, header, str(args.task_index)),
            check=True,
            env={**os.environ, **numerical_thread_environment()},
        )
        return 0

    workspace_python(WORKSPACE, args.venv)
    request = execution_request(args, load) if args.verb == "run" else None
    return execute_load(args, request) if load else execute_alna(args, request)


def main(load: bool) -> int:
    """
    Converts malformed configuration, pending inputs and execution failures to documented exits.
    """

    parser = parser_for(load)
    args = parser.parse_args()

    try:

        if args.verb == "run":

            execution_request(args, load)

        if args.verb in ("prepare", "run"):

            workspace_python(WORKSPACE, args.venv)

        if args.verb in ("prepare", "run"):

            if load:

                load_studies.read_recipe(args.config.resolve())

            else:

                alna_studies.read_recipe(args.config.resolve(), verify_sources=False)

    except ValueError as error:

        print(str(error), file=sys.stderr)
        return 2

    except FileNotFoundError as error:

        print(str(error), file=sys.stderr)
        return 3

    try:

        return dispatch(args, load)

    except BlockingIOError as error:

        print(str(error), file=sys.stderr)
        return 4

    except FileNotFoundError as error:

        print(str(error), file=sys.stderr)
        return 3

    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:

        print(str(error), file=sys.stderr)
        return 1
