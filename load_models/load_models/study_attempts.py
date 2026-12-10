"""
Records immutable attempt events and propagates worker termination.
"""

import resource
import sys
import time
from pathlib import Path
from types import FrameType
from typing import NoReturn

from .study_records import atomic_json, now

__all__ = ["event", "terminated", "write_measurements"]


def write_measurements(attempt: Path, wall: float, cpu: float, scope: str, enabled: bool) -> None:
    """
    Records worker clocks and process-lifetime peak memory without reading scientific files.
    """

    if not enabled:

        return

    atomic_json(
        attempt / "measurements.json",
        {
            "wall_seconds": time.monotonic() - wall,
            "cpu_seconds": time.process_time() - cpu,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "scope": scope,
            "method": "monotonic/process_time/getrusage; one worker, no children",
            "unavailable_reason": None,
        },
    )


def event(attempt: Path, state: str, reason: str | None = None) -> None:
    """
    Appends one immutable numbered state event while holding the task lock.
    """

    directory = attempt / "events"
    sequence = len(tuple(directory.glob("*.json"))) + 1
    atomic_json(
        directory / f"{sequence:06d}.json",
        {"sequence": sequence, "at": now(), "state": state, "reason": reason},
    )


def terminated(signum: int, unused_frame: FrameType | None) -> NoReturn:
    """
    Unwinds a terminated worker so its immutable interruption event can be recorded.
    """

    raise SystemExit(128 + signum)
