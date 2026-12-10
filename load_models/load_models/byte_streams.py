"""
Hashes the exact sequential bytes consumed or emitted by NumPy serialization.
"""

import hashlib
import io
from collections.abc import Buffer
from typing import BinaryIO

__all__ = ["DigestWriter", "DigestReader"]


class DigestWriter(io.RawIOBase):
    """
    Prevents NumPy's direct-descriptor fast path from bypassing the checksum.
    """

    def __init__(self, stream: BinaryIO) -> None:
        super().__init__()
        self.stream = stream
        self.digest = hashlib.sha256()
        self.byte_count = 0

    def writable(self) -> bool:
        """
        Declares sequential write support.
        """

        return True

    def write(self, data: Buffer, /) -> int:
        """
        Rejects a short write before accepting its checksum receipt.
        """

        view = memoryview(data)
        size = self.stream.write(view)

        if size != view.nbytes:

            raise OSError("Incomplete serialized payload write.")

        self.digest.update(view)
        self.byte_count += size
        return size


class DigestReader(io.RawIOBase):
    """
    Hashes sequential decoder reads without reopening or retaining serialized arrays.
    """

    def __init__(self, stream: BinaryIO) -> None:
        super().__init__()
        self.stream = stream
        self.digest = hashlib.sha256()
        self.byte_count = 0

    def readable(self) -> bool:
        """
        Declares sequential read support.
        """

        return True

    def read(self, size: int = -1, /) -> bytes:
        """
        Updates the digest from the exact bytes given to the decoder.
        """

        payload = self.stream.read(size)
        self.digest.update(payload)
        self.byte_count += len(payload)
        return payload
