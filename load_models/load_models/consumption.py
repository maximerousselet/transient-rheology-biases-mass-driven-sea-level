"""
Authenticates immutable input bytes once before decoding resident numerical arrays.
"""

import hashlib
import importlib
import os
import stat
from collections.abc import Sequence

import xarray as xr
from xarray.backends import NetCDF4DataStore

from .contracts import InputProvenance

__all__ = ["read_verified_bytes", "read_verified_dataset"]


def fingerprint(value: os.stat_result) -> tuple[int, int, int, int, int]:
    """
    Pins an open inode's identity and mutation counters during consumption.
    """

    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def read_verified_bytes(source: InputProvenance) -> bytes:
    """
    Rejects symlinks, replacement and mutation while retaining only the pinned file's bytes.
    """

    if not source.path.is_absolute() or source.size_bytes < 0:

        raise ValueError("Consumed sources require absolute paths and nonnegative sizes.")

    descriptor = os.open(source.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)

    with os.fdopen(descriptor, "rb") as stream:

        before = os.fstat(stream.fileno())

        if not stat.S_ISREG(before.st_mode) or before.st_size != source.size_bytes:

            raise ValueError(f"Consumed input size or file type differs: {source.path}.")

        content = stream.read(source.size_bytes + 1)
        after = os.fstat(stream.fileno())
        current = source.path.lstat()

    if fingerprint(before) != fingerprint(after) or fingerprint(after) != fingerprint(current):

        raise ValueError(f"Input changed during consumption: {source.path}.")

    if len(content) != source.size_bytes or hashlib.sha256(content).hexdigest() != source.sha256:

        raise ValueError(f"Consumed input SHA256 differs: {source.path}.")

    return content


def read_verified_dataset(
    source: InputProvenance, variables: Sequence[str] | None = None
) -> xr.Dataset:
    """
    Decodes verified NetCDF bytes in memory, selecting variables before materialization.
    """

    content = read_verified_bytes(source)

    module = importlib.import_module("netCDF4")

    with module.Dataset("verified-input", mode="r", memory=content) as backing:

        store = NetCDF4DataStore(backing)

        dataset = xr.open_dataset(store)
        selected = dataset if variables is None else dataset[list(variables)]
        return selected.load()
