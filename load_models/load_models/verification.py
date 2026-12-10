"""
Shares byte verification only within one synchronous preparation or audit operation.
"""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

type Fingerprint = tuple[int, int, int, int, int]
VERIFIED: ContextVar[dict[tuple[Path, Fingerprint], str] | None] = ContextVar(
    "load_preparation_verified", default=None
)

__all__ = ["verification_scope", "file_digest"]


@contextmanager
def verification_scope() -> Iterator[None]:
    """
    Discards all memoized hashes when the operation ends; workers verify independently.
    """

    if VERIFIED.get() is not None:

        yield
        return

    token = VERIFIED.set({})

    try:

        yield

    finally:

        VERIFIED.reset(token)


def file_digest(path: Path) -> str:
    """
    Rehashes changed files, including same-size replacements, within a bounded verification scope.
    """

    resolved = path.resolve()
    stat = resolved.stat()
    fingerprint = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    key = (resolved, fingerprint)
    verified = VERIFIED.get()

    if verified is not None and key in verified:

        return verified[key]

    with resolved.open("rb") as stream:

        value = hashlib.file_digest(stream, "sha256").hexdigest()

    after = resolved.stat()

    if fingerprint != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):

        raise ValueError(f"Input changed during verification: {path}.")

    if verified is not None:

        verified[key] = value
    return value
