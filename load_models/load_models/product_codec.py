"""
Serializes contract payloads with explicit real/imaginary arrays and no pickle execution.
"""

import hashlib
from collections.abc import Callable, Hashable
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Literal, TypeAlias, Union, get_args, get_origin, get_type_hints

import numpy as np
import xarray as xr

from . import contracts
from .byte_streams import DigestReader, DigestWriter

Json: TypeAlias = None | bool | int | str | list["Json"] | dict[str, "Json"]
ArrayWriter: TypeAlias = Callable[[np.ndarray], str]
ArrayReader: TypeAlias = Callable[[str], np.ndarray]

CONTRACT_TYPES: dict[str, type] = {
    name: getattr(contracts, name)
    for name in contracts.__all__
    if isinstance(getattr(contracts, name), type) and is_dataclass(getattr(contracts, name))
}

__all__ = [
    "Json",
    "encode",
    "decode",
    "array_bytes",
    "array_digest",
    "disk_writer",
    "verified_disk_reader",
    "encode_collection",
    "encode_scientific",
    "string_mapping",
    "restore_array",
    "restore_collection",
    "matches_annotation",
    "restore_contract",
    "restore_labelled",
]


def array_bytes(array: np.ndarray) -> np.ndarray:
    """
    Converts object string coordinates to pickle-free Unicode storage.
    """

    if array.dtype.hasobject:

        if not all(isinstance(item, str) for item in array.flat):

            raise ValueError("Object arrays may contain only string labels.")

        return array.astype(str)

    return array


def array_digest(array: np.ndarray) -> str:
    """
    Hashes C-order values with at most one MiB of conversion storage per block.
    """

    stored = array_bytes(array)
    digest = hashlib.sha256(str((stored.dtype.str, stored.shape)).encode())
    iterator = np.nditer(
        stored,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="C",
        buffersize=max(1, 1048576 // stored.dtype.itemsize),
    )

    for block in iterator:

        if not isinstance(block, np.ndarray):

            raise TypeError("Array hashing requires one numeric operand.")

        digest.update(block.tobytes(order="C"))

    return digest.hexdigest()


def disk_writer(directory: Path, receipts: dict[str, str] | None = None) -> ArrayWriter:
    """
    Returns a serial sidecar writer scoped to a fresh product directory.
    """

    directory.mkdir()
    names: dict[str, str] = {}

    def write(array: np.ndarray) -> str:
        """
        Writes one non-object array without permitting pickle.
        """

        identity = array_digest(array)

        if identity in names:

            return names[identity]

        name = f"{len(names):06d}.npy"
        names[identity] = name

        with (directory / name).open("xb") as stream:

            writer = DigestWriter(stream)
            np.save(writer, array_bytes(array), allow_pickle=False)

        if receipts is not None:

            receipts[f"arrays/{name}"] = writer.digest.hexdigest()

        return name

    return write


def verified_disk_reader(directory: Path, inventory: dict[str, str]) -> ArrayReader:
    """
    Verifies each selected sidecar while decoding, caching only duplicate references.
    """

    cache: dict[str, np.ndarray] = {}

    def read(name: str) -> np.ndarray:
        """
        Rejects unsafe paths, extra bytes and changed content before returning an array.
        """

        if Path(name).name != name or Path(name).suffix != ".npy":

            raise ValueError("Invalid product array path.")

        if name in cache:

            return cache[name]

        path = directory / name

        if path.is_symlink():

            raise ValueError("Invalid product array path.")

        with path.open("rb") as stream:

            reader = DigestReader(stream)

            try:

                result = np.lib.format.read_array(reader, allow_pickle=False)

            except (ValueError, EOFError) as error:

                raise ValueError(
                    f"Product checksum or array format mismatch: arrays/{name}."
                ) from error

            if reader.read(1) or reader.digest.hexdigest() != inventory.get(f"arrays/{name}"):

                raise ValueError(f"Product checksum mismatch: arrays/{name}.")

        cache[name] = result
        return result

    return read


def encode(value: object, write: ArrayWriter) -> Json:
    """
    Encodes only explicit contract types and supported scientific metadata.
    """

    if value is None or isinstance(value, (bool, int, str)):

        result: Json = value

    elif isinstance(value, float):

        result = {"kind": "float", "value": value.hex()}

    elif isinstance(value, np.generic):

        result = encode(np.asarray(value), write)

    elif isinstance(value, Path):

        result = {"kind": "path", "value": str(value)}

    elif isinstance(value, (tuple, list, dict)):

        result = encode_collection(value, write)

    else:

        result = encode_scientific(value, write)

    return result


def encode_collection(value: tuple | list | dict, write: ArrayWriter) -> Json:
    """
    Encodes sequences and mappings with explicit container types.
    """

    if isinstance(value, (tuple, list)):

        return {
            "kind": "tuple" if isinstance(value, tuple) else "list",
            "items": [encode(item, write) for item in value],
        }

    if isinstance(value, dict):

        return {
            "kind": "mapping",
            "items": [[encode(key, write), encode(item, write)] for key, item in value.items()],
        }

    raise ValueError("Unsupported collection type.")


def encode_scientific(value: object, write: ArrayWriter) -> Json:
    """
    Encodes labelled arrays and frozen contract objects.
    """

    if isinstance(value, np.ndarray):

        parts = [value.real, value.imag] if np.iscomplexobj(value) else [value]
        return {
            "kind": "array",
            "dtype": value.dtype.str,
            "parts": [write(part) for part in parts],
        }

    if isinstance(value, xr.DataArray):

        return {
            "kind": "dataarray",
            "name": encode(value.name, write),
            "variable": encode(value.variable, write),
            "coords": encode(dict(value.coords.variables), write),
        }

    if isinstance(value, xr.Dataset):

        return {
            "kind": "dataset",
            "variables": encode(dict(value.data_vars.variables), write),
            "coords": encode(dict(value.coords.variables), write),
            "attrs": encode(value.attrs, write),
        }

    if isinstance(value, xr.Variable):

        return {
            "kind": "variable",
            "dims": encode(value.dims, write),
            "data": encode(value.values, write),
            "attrs": encode(value.attrs, write),
        }

    if is_dataclass(value) and not isinstance(value, type):

        return {
            "kind": "contract",
            "type": type(value).__name__,
            "fields": encode(
                {field.name: getattr(value, field.name) for field in fields(value)},
                write,
            ),
        }

    raise ValueError(f"Unsupported product value: {type(value).__name__}.")


def string_mapping(value: object) -> dict[str, object]:
    """
    Validates named labelled-array fields and attributes at the parsing boundary.
    """

    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):

        raise ValueError("Expected a mapping with string keys.")

    return {str(key): item for key, item in value.items()}


def restore_array(value: dict[str, Json], read: ArrayReader) -> np.ndarray:
    """
    Restores separate complex components without losing signed zero or dtype.
    """

    parts, dtype = value["parts"], value["dtype"]

    if (
        not isinstance(parts, list)
        or not isinstance(dtype, str)
        or not all(isinstance(part, str) for part in parts)
    ):

        raise ValueError("Invalid encoded array.")

    arrays = [read(str(part)) for part in parts]
    target = np.dtype(dtype)

    if len(arrays) not in (1, 2) or (len(arrays) == 2) != (target.kind == "c"):

        raise ValueError("Complex array parts do not match the declared dtype.")

    if len(arrays) == 1:

        return arrays[0].astype(target)

    if arrays[0].shape != arrays[1].shape:

        raise ValueError("Complex array components require identical shapes.")

    result = np.empty(arrays[0].shape, dtype=target)
    result.real = arrays[0]
    result.imag = arrays[1]
    return result


def restore_collection(value: dict[str, Json], read: ArrayReader) -> object:
    """
    Restores explicit sequence or mapping nodes without evaluating Python expressions.
    """

    items = value["items"]

    if not isinstance(items, list):

        raise ValueError("Encoded collection must contain a list.")

    if value["kind"] == "mapping":

        result: dict[Hashable, object] = {}

        for pair in items:

            if not isinstance(pair, list) or len(pair) != 2:

                raise ValueError("Invalid encoded mapping pair.")

            key = decode(pair[0], read)

            if not isinstance(key, Hashable):

                raise ValueError("Mapping keys must be hashable.")

            result[key] = decode(pair[1], read)

        return result

    sequence = [decode(item, read) for item in items]
    return tuple(sequence) if value["kind"] == "tuple" else sequence


def matches_annotation(value: object, annotation: object) -> bool:
    """
    Checks the finite type vocabulary used by version-one frozen contracts.
    """

    origin, arguments = get_origin(annotation), get_args(annotation)

    if origin is Literal:

        return any(type(value) is type(item) and value == item for item in arguments)

    if origin in (Union, UnionType):

        return any(matches_annotation(value, item) for item in arguments)

    if origin is tuple:

        valid = False

        if isinstance(value, tuple):

            if len(arguments) == 2 and arguments[1] is Ellipsis:

                valid = all(matches_annotation(item, arguments[0]) for item in value)

            else:

                valid = len(value) == len(arguments) and all(
                    matches_annotation(item, item_type)
                    for item, item_type in zip(value, arguments, strict=True)
                )

        return valid

    if annotation is float:

        return isinstance(value, (float, int)) and not isinstance(value, bool)

    return isinstance(annotation, type) and isinstance(value, annotation)


def restore_contract(restored: dict[str, object]) -> object:
    """
    Constructs only known contracts after checking every annotated field.
    """

    name = restored["type"]
    arguments = string_mapping(restored["fields"])

    if not isinstance(name, str) or name not in CONTRACT_TYPES:

        raise ValueError("Unknown contract type.")

    constructor = CONTRACT_TYPES[name]
    annotations = get_type_hints(constructor)

    if name == "HistoryPolicy" and set(arguments) == set(annotations) - {"history_method"}:

        # Preserve old metadata without silently assigning a new scientific interpretation.
        arguments["history_method"] = None

    if set(arguments) != set(annotations) or any(
        not matches_annotation(value, annotations[key]) for key, value in arguments.items()
    ):

        raise ValueError(f"Invalid field types for contract {name}.")

    return constructor(**arguments)


def restore_labelled(kind: str, restored: dict[str, object]) -> object:
    """
    Validates labelled-array structures before invoking Xarray constructors.
    """

    if kind == "variable":

        dims, data = restored["dims"], restored["data"]

        if (
            not isinstance(dims, tuple)
            or not all(isinstance(dim, str) for dim in dims)
            or not isinstance(data, np.ndarray)
        ):

            raise ValueError("Invalid labelled variable dimensions or array.")

        return xr.Variable(dims, data, attrs=string_mapping(restored["attrs"]))

    coords = string_mapping(restored["coords"])

    if kind == "dataarray":

        variable, name = restored["variable"], restored["name"]

        if not isinstance(variable, xr.Variable) or (
            name is not None and not isinstance(name, Hashable)
        ):

            raise ValueError("Invalid DataArray variable or name.")

        return xr.DataArray(variable, coords=coords, name=name)

    return xr.Dataset(
        string_mapping(restored["variables"]),
        coords=coords,
        attrs=string_mapping(restored["attrs"]),
    )


def decode(value: Json, read: ArrayReader) -> object:
    """
    Restores whitelisted payloads without importing names supplied by a file.
    """

    if not isinstance(value, dict):

        if value is None or isinstance(value, (bool, int, str)):

            return value

        raise ValueError("Invalid encoded product value.")

    kind = value.get("kind")

    if kind == "array":

        return restore_array(value, read)

    if kind in ("mapping", "tuple", "list"):

        return restore_collection(value, read)

    restored = {key: decode(item, read) for key, item in value.items() if key != "kind"}

    if kind in ("float", "path") and isinstance(restored["value"], str):

        return float.fromhex(restored["value"]) if kind == "float" else Path(restored["value"])

    if kind in ("variable", "dataarray", "dataset"):

        result = restore_labelled(str(kind), restored)

    elif kind == "contract":

        result = restore_contract(restored)

    else:

        raise ValueError("Unknown encoded product kind.")

    return result
