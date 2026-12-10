"""
Authenticates one directly addressed record with a fixed-depth Merkle proof.
"""

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from .publication import write_chunks

__all__ = ["IndexedRecord", "canonical", "write_records", "read_record"]
HEADER_SIZE = 16384
RECORD_LIMIT = 1024 * 1024
DEPTH = 64


def canonical(value: object) -> bytes:
    """
    Encodes deterministic JSON and rejects nonfinite numbers.
    """

    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def hash_bytes(value: bytes) -> bytes:
    """
    Returns a binary SHA256 digest.
    """

    return hashlib.sha256(value).digest()


def branch(left: bytes, right: bytes) -> bytes:
    """
    Separates internal nodes from leaves.
    """

    return hash_bytes(b"\x01" + left + right)


def leaf(context: bytes, index: int, payload: bytes) -> bytes:
    """
    Binds a record to its zero-based position and shared execution metadata.
    """

    return hash_bytes(b"\x00" + context + index.to_bytes(8, "big") + hash_bytes(payload))


def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """
    Rejects duplicate JSON keys rather than silently accepting substitutions.
    """

    result: dict[str, object] = {}

    for key, value in pairs:

        if key in result:

            raise ValueError("Duplicate JSON key.")

        result[key] = value

    return result


def decode(payload: bytes) -> dict[str, object]:
    """
    Requires an object with unambiguous canonical JSON contents.
    """

    value: object = json.loads(payload, object_pairs_hook=object_pairs)

    if not isinstance(value, dict) or canonical(value) != payload.rstrip(b" "):

        raise ValueError("Record must contain canonical JSON.")

    return value


def read_bounded(path: Path, limit: int) -> bytes:
    """
    Reads one regular nonsymlink file without trusting its advertised size.
    """

    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)

    with os.fdopen(descriptor, "rb") as stream:

        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):

            raise ValueError("Record must be a regular file.")

        payload = stream.read(limit + 1)

    if len(payload) > limit:

        raise ValueError("Record exceeds its byte limit.")

    return payload


@dataclass(frozen=True)
class IndexedRecord:
    """
    Holds authenticated shared metadata and the selected one-based record.
    """

    index: int
    count: int
    metadata: dict[str, object]
    payload: dict[str, object]
    header_sha256: str


def write_records(
    directory: Path, metadata: dict[str, object], records: list[dict[str, object]]
) -> Path:
    """
    Reserves an immutable inventory and publishes its content-addressed header last.
    """

    if not records or len(records) >= 2**DEPTH:

        raise ValueError("Inventory must contain between one and 2**64-1 records.")

    directory.mkdir(parents=True, exist_ok=False)
    context = hash_bytes(canonical(metadata))
    encoded = [canonical(record) for record in records]

    if any(len(payload) > RECORD_LIMIT for payload in encoded):

        raise ValueError("Record exceeds its byte limit.")

    levels, defaults = merkle_levels(context, encoded)
    publish_rows(directory, encoded, levels, defaults)

    header = canonical(
        {
            "schema": "indexed-records/v1",
            "count": len(records),
            "metadata": metadata,
            "root": levels[-1][0].hex(),
        }
    )

    if len(header) > HEADER_SIZE:

        raise ValueError("Execution metadata exceeds the fixed header size.")

    header = header.ljust(HEADER_SIZE, b" ")
    destination = directory / f"header-{hash_bytes(header).hex()}.json"
    durable_write(destination, header)
    return destination


def merkle_levels(context: bytes, encoded: list[bytes]) -> tuple[list[list[bytes]], list[bytes]]:
    """
    Builds the fixed-depth authentication tree in linear preparation memory.
    """

    levels = [[leaf(context, index, payload) for index, payload in enumerate(encoded)]]
    defaults = [hash_bytes(b"\x02")]

    for level in range(DEPTH):

        nodes = levels[-1]
        levels.append(
            [
                branch(
                    nodes[index],
                    nodes[index + 1] if index + 1 < len(nodes) else defaults[level],
                )
                for index in range(0, len(nodes), 2)
            ]
        )
        defaults.append(branch(defaults[-1], defaults[-1]))

    return levels, defaults


def publish_rows(
    directory: Path,
    encoded: list[bytes],
    levels: list[list[bytes]],
    defaults: list[bytes],
) -> None:
    """
    Publishes directly addressable payloads and constant-size proofs.
    """

    for index, payload in enumerate(encoded):

        position = index
        proof = bytearray()

        for level in range(DEPTH):

            sibling = position ^ 1
            nodes = levels[level]
            proof.extend(nodes[sibling] if sibling < len(nodes) else defaults[level])
            position //= 2

        durable_write(directory / f"{index + 1:020d}.json", payload)
        durable_write(directory / f"{index + 1:020d}.proof", bytes(proof))


def durable_write(path: Path, payload: bytes) -> None:
    """
    Makes a complete file visible without replacing a concurrent publication.
    """

    write_chunks(path, (payload,))


def read_record(header: Path, index: int) -> IndexedRecord:
    """
    Verifies three bounded files without enumerating unrelated tasks.
    """

    raw = read_bounded(header, HEADER_SIZE)
    digest = hash_bytes(raw).hex()

    if len(raw) != HEADER_SIZE or header.name != f"header-{digest}.json":

        raise ValueError("Indexed header checksum does not match its pinned name.")

    value = decode(raw)
    count = value.get("count")
    metadata = value.get("metadata")
    root = value.get("root")

    if (
        value.get("schema") != "indexed-records/v1"
        or not isinstance(count, int)
        or isinstance(count, bool)
        or not 1 <= count < 2**DEPTH
    ):

        raise ValueError("Invalid indexed record selection or header.")

    if not isinstance(metadata, dict) or not isinstance(root, str):

        raise ValueError("Invalid indexed record metadata.")

    if not isinstance(index, int) or isinstance(index, bool) or not 1 <= index <= count:

        raise ValueError("Invalid indexed record selection.")

    payload = read_bounded(header.parent / f"{index:020d}.json", RECORD_LIMIT)
    proof = read_bounded(header.parent / f"{index:020d}.proof", 32 * DEPTH)

    if len(proof) != 32 * DEPTH:

        raise ValueError("Invalid indexed record proof length.")

    node = leaf(hash_bytes(canonical(metadata)), index - 1, payload)
    position = index - 1

    for level in range(DEPTH):

        sibling = proof[level * 32 : (level + 1) * 32]
        node = branch(sibling, node) if position % 2 else branch(node, sibling)
        position //= 2

    if node.hex() != root:

        raise ValueError("Indexed record authentication failed.")

    return IndexedRecord(index, count, metadata, decode(payload), digest)
