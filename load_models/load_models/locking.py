"""
Holds nonblocking process-lifetime locks without persistent directory ownership markers.
"""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = ["kernel_lock"]


@contextmanager
def kernel_lock(path: Path, blocking: bool = False) -> Iterator[None]:
    """
    Keeps the lock inode permanently, letting the kernel release ownership after process death.
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a+b") as stream:

        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))

        try:

            yield

        finally:

            fcntl.flock(stream, fcntl.LOCK_UN)
