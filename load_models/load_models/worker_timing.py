"""
Measures optional production worker runs without changing scientific product identity.
"""

import json
import os
import resource
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from symbolic_base_models import validate_output_directory

from .contracts import BatchPolicy, CompactRunSpec, RunSpec
from .jobs import run_worker
from .products import result_directory

__all__ = ["measure_worker"]


def measure_worker(spec: RunSpec, root: Path, batches: BatchPolicy, report: Path) -> Path:
    """
    Records worker wall/CPU seconds and process peak RSS, including failure and verified resume.
    """

    validate_output_directory(root, "load_models")
    validate_output_directory(report, "load_models")
    report.parent.mkdir(parents=True, exist_ok=True)
    measurement: dict[str, object] = {
        "task_id": spec.task_id,
        "worker_pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "batches": asdict(batches),
        "resumed": result_directory(CompactRunSpec(spec), root).exists(),
        "status": "running",
        "scope": "run_worker including input loading, calculation/publication or verified resume",
    }

    with report.open("x", encoding="utf-8") as stream:

        json.dump(measurement, stream, indent=2)
        stream.flush()
        started, cpu_started = time.perf_counter(), time.process_time()

        try:

            destination = run_worker(spec, root, batches)
            measurement.update(status="completed", result_path=str(destination))
            return destination

        finally:

            measurement.update(
                status="completed" if measurement["status"] == "completed" else "failed",
                elapsed_seconds=time.perf_counter() - started,
                cpu_seconds=time.process_time() - cpu_started,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            )
            stream.seek(0)
            json.dump(measurement, stream, indent=2)
            stream.write("\n")
            stream.truncate()
