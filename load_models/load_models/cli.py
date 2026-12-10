"""
Exposes manifest-bound workers and local or SLURM launch modes without import-time execution.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from symbolic_base_models import output_directory

from .contracts import BatchPolicy
from .jobs import (
    THREAD_ENVIRONMENT,
    SlurmResources,
    build_slurm_script,
    read_manifest,
    run_local,
    run_worker,
    submit_slurm,
    workspace_python,
)
from .worker_timing import measure_worker

__all__ = ["main", "parse_arguments"]


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """
    Parses common frozen inputs and mode-specific execution controls.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    for mode in ("worker", "local", "submit", "script"):

        command = modes.add_parser(mode)
        command.add_argument("--harmonic-width", type=int, default=256)
        command.add_argument("--frequency-width", type=int, default=BatchPolicy().frequency_width)

        command.add_argument("--time-width", type=int, default=64)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument(
            "--run-root",
            type=Path,
            default=output_directory("load_models"),
        )

        if mode == "worker":

            command.add_argument("--index", type=int, required=True)
            command.add_argument("--timing-report", type=Path)

        if mode in ("local", "submit"):

            command.add_argument("--max-running", type=int, default=1)
            command.add_argument("--dry-run", action="store_true")

        if mode == "submit":

            command.add_argument("--wait", action="store_true")
            command.add_argument("--account")
            command.add_argument("--partition")
            command.add_argument("--time", default="01:00:00")
            command.add_argument("--mem", default="4G")
            command.add_argument("--cpus-per-task", type=int, default=1)
            command.add_argument("--python-module")
            command.add_argument("--export-script", type=Path)

    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """
    Returns nonzero on task, submission or verification failure.
    """

    args = parse_arguments(arguments)

    try:

        batches = BatchPolicy(args.harmonic_width, args.frequency_width, args.time_width)

        if args.mode == "worker":

            if (
                any(os.environ.get(name) != value for name, value in THREAD_ENVIRONMENT.items())
                or Path(sys.executable).absolute() != workspace_python()
            ):

                command = [
                    str(workspace_python()),
                    "-m",
                    "load_models.cli",
                    *(arguments if arguments is not None else sys.argv[1:]),
                ]
                return subprocess.run(
                    command, env={**os.environ, **THREAD_ENVIRONMENT}, check=False
                ).returncode

            tasks = read_manifest(args.manifest)

            if not 1 <= args.index <= len(tasks):

                raise ValueError("Worker index is outside the one-based manifest range.")

            spec = tasks[args.index - 1]
            print(
                measure_worker(spec, args.run_root, batches, args.timing_report)
                if args.timing_report is not None
                else run_worker(spec, args.run_root, batches)
            )

        elif args.mode == "local":

            if args.dry_run:

                print("\n".join(spec.task_id for spec in read_manifest(args.manifest)))

            else:

                run_local(args.manifest, args.run_root, args.max_running, batches)

        elif args.mode == "submit":

            print(
                submit_slurm(
                    args.manifest,
                    args.run_root,
                    args.max_running,
                    args.wait,
                    args.dry_run,
                    SlurmResources(
                        args.account,
                        args.partition,
                        args.time,
                        args.mem,
                        args.cpus_per_task,
                        args.python_module,
                    ),
                    batches,
                    export_script=args.export_script,
                )
            )

        else:

            read_manifest(args.manifest)
            print(build_slurm_script(args.manifest, args.run_root, batches), end="")

    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as error:

        print(f"load_models: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
