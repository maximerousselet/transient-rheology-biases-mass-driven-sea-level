"""
Publishes streamed bytes exclusively and returns a receipt for their exact contents.
"""

import hashlib
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

__all__ = ["ByteReceipt", "write_chunks"]


@dataclass(frozen=True)
class ByteReceipt:
    """
    Identifies bytes durably written by one publication operation.
    """

    path: Path
    sha256: str
    size_bytes: int


def write_chunks(destination: Path, chunks: Iterable[bytes]) -> ByteReceipt:
    """
    Flushes a complete file and publishes without overwriting another publisher's result.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4()}.pending")
    checksum = hashlib.sha256()
    size = 0

    try:

        with temporary.open("xb") as stream:

            for chunk in chunks:

                if stream.write(chunk) != len(chunk):

                    raise OSError("Incomplete publication write.")

                checksum.update(chunk)
                size += len(chunk)

            stream.flush()
            os.fsync(stream.fileno())

        os.link(temporary, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)

        try:

            os.fsync(descriptor)

        finally:

            os.close(descriptor)

    finally:

        temporary.unlink(missing_ok=True)

    return ByteReceipt(destination, checksum.hexdigest(), size)
