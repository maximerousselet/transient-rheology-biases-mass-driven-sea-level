"""
Provides recording commands for shell workflow tests without scheduler submission.
"""

import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from load_models.inputs import bundled_sources
from load_models.study_recipe import read_recipe
from load_models.study_records import file_ref, wire
from numerical_runtime import numerical_thread_settings

__all__ = [
    "workflow_commands",
    "verify_coordinator_submission",
    "preparation_preview",
    "command",
    "pipeline_template",
]
WORKSPACE = Path(__file__).resolve().parents[1]
PYTHON = WORKSPACE / "workspace_venv" / "bin" / "python"


def workflow_commands(tmp_path: Path, data_root: Path) -> None:
    """
    Installs a recording interpreter and a scheduler that executes submitted script bytes.
    """

    interpreter = tmp_path / "workspace_venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    log = tmp_path / "invocation.log"
    interpreter.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'if [[ "$1" == -c && "$2" == *default_data_root* ]]; then\n'
        f"printf '%s\\n' {shlex.quote(str(data_root))}; exit 0; fi\n"
        'if [[ "$1" == -c && "$2" == *output_directory* ]]; then echo /native; exit 0; fi\n'
        'if [[ "$1" == python_scripts/load_models_pipeline.py && "$2" != run ]]; then\n'
        f'printf "%s\\n" "$@" >> {shlex.quote(str(tmp_path / "preparation.log"))}; exit 0; fi\n'
        f'if [[ "$1" == -c ]]; then exec {shlex.quote(sys.executable)} "$@"; fi\n'
        f"printf '%s\\n' \"${{WORKSPACE_VALIDATION_RUNTIME_ONLY:-}}\" "
        f'"${{LOAD_PIPELINE_TEST_EXECUTION:-}}" "$@" "${{GRACE_PIPELINE_DATA_ROOT:-}}" '
        f"> {shlex.quote(str(log))}\n",
        encoding="utf-8",
    )
    interpreter.chmod(0o755)
    scheduler = tmp_path / "bin/sbatch"
    scheduler.parent.mkdir()
    scheduler.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        f'printf "%s\\n" "$@" > {shlex.quote(str(tmp_path / "scheduler.log"))}\n'
        f'cat > {shlex.quote(str(tmp_path / "coordinator.sh"))}\n'
        f'bash {shlex.quote(str(tmp_path / "coordinator.sh"))}\n'
        'echo "Submitted batch job 123"\n',
        encoding="utf-8",
    )
    scheduler.chmod(0o755)


def verify_coordinator_submission(root: Path, stdout: str) -> None:
    """
    Requires asynchronous scheduler acceptance and separate coordinator resources.
    """

    arguments = (root / "scheduler.log").read_text()
    assert "--wait" not in arguments
    assert "24:00:00" in arguments and "20G" in arguments
    assert "Submitted batch job 123" in stdout
    assert "Coordinator log:" in stdout


def preparation_preview(
    workspace: Path,
    output: Path,
    arguments: list[str],
    products: tuple[str, ...],
    branches: tuple[str, ...],
    mssa_ready: bool = True,
) -> subprocess.CompletedProcess[str]:
    """
    Exercises preparation CLI parsing and source selection without native numerical execution.
    """

    harness = """
import json
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
import load_pipeline_cli as cli
output, arguments, products, branches, ready = json.loads(sys.argv[2])
def inventory(mission, selected, actual):
    assert actual == tuple(branches)
    if not ready and "mssa" in actual: raise ValueError("MSSA is not ready.")
    return Path(output) / "inventory.json"
def prepare(root, locations, native):
    assert native
    assert locations.products == tuple(products)
    return root / "load-template.json"
sys.argv = ["pipeline", "prepare-inputs", *arguments, "--output-root", output]
with patch.object(cli, "selected_inventory", inventory), patch.object(cli, "prepare_template", prepare):
    sys.exit(cli.main())
"""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            harness,
            str(workspace),
            json.dumps((str(output), arguments, products, branches, mssa_ready)),
        ],
        cwd=output,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )


def command(script: str, arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """
    Invokes the installed workspace environment independently of the caller's directory.
    """

    return subprocess.run(
        [str(PYTHON), str(WORKSPACE / "python_scripts" / script), *arguments],
        cwd=cwd,
        env={
            **os.environ,
            **({"MPLCONFIGDIR": str(cwd / ".mpl")} if cwd != WORKSPACE else {}),
            **numerical_thread_settings(),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )


def pipeline_template(root: Path) -> Path:
    """
    Pins metadata-only design inputs; only the historical CSV is parsed during design/preview.
    """

    template = read_recipe(WORKSPACE / "load_models/examples/coarse_study.json")
    source = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    pinned = replace(file_ref(source.path, source.path.parent, source.role), path=str(source.path))
    template = replace(
        template,
        collection=pinned,
        products=tuple(
            replace(
                item,
                source=pinned,
                producer_record=pinned,
                declarations=pinned,
                ewh_reference=replace(item.ewh_reference, source=pinned),
            )
            for item in template.products
        ),
        sources=replace(
            template.sources,
            frederikse_csv=pinned,
            pole_c01=pinned,
            spatial_geometry=pinned,
            ddk5_kernel=pinned,
            ddk7_kernel=pinned,
        ),
    )
    path = root / "load-template.json"
    path.write_text(json.dumps(wire(template)), encoding="utf-8")
    return path
