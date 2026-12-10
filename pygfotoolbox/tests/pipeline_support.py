"""
Launches scientific checks with inherited numerical settings and retained products.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from pyGFOToolbox.config import mission_dir


def run_scientific_pipeline(pipeline: str, interval: int, months: int | None = None) -> Path:
    """
    Runs a fresh external workflow and returns its directory only after successful checks.
    """

    workspace = Path(__file__).resolve().parents[2]
    output = Path(mission_dir) / "pipeline_validation" / f"scientific-test-{uuid4().hex}"
    command = [
        sys.executable,
        str(workspace / "python_scripts" / "grace_pipeline.py"),
        "--pipeline",
        pipeline,
        "--interval",
        str(interval),
        "--output",
        str(output),
        "--end-date",
        "2026-05-31",
    ]

    data_root = os.environ.get("GRACE_PIPELINE_DATA_ROOT")

    if data_root:

        command.extend(["--data-root", str(Path(data_root).resolve())])

    if months is not None:

        command.extend(["--months", str(months)])

    subprocess.run(
        command,
        cwd=workspace,
        check=True,
    )
    assert (output / "SUCCESS").is_file()
    options = json.loads((output / "options.json").read_text())
    assert options["end_date"] == "2026-05-31"
    coverage = json.loads((output / "coverage.json").read_text())
    assert set(coverage) == {"CSR", "GFZ", "JPL", "ITSG"}
    assert all(record["selected_last"][:10] <= "2026-05-31" for record in coverage.values())
    return output
