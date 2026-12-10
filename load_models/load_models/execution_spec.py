"""
Embeds bounded specification arrays in authenticated task rows without external sidecars.
"""

import base64
import io
import json

import numpy as np

from .contracts import RunSpec
from .product_codec import Json, decode, encode

__all__ = ["encode_array", "decode_array", "encode_spec", "decode_spec"]
PREFIX = "inline-npy/v1:"


def encode_array(values: np.ndarray) -> str:
    """
    Preserves exact dtype, shape and bytes in a pickle-free inline array reference.
    """

    stream = io.BytesIO()
    np.save(stream, values, allow_pickle=False)
    return PREFIX + base64.b64encode(stream.getvalue()).decode("ascii")


def decode_array(reference: str) -> np.ndarray:
    """
    Rejects external sidecars and malformed or trailing inline payload bytes.
    """

    if not reference.startswith(PREFIX):

        raise ValueError("Execution specifications require inline array bytes.")

    stream = io.BytesIO(base64.b64decode(reference[len(PREFIX) :], validate=True))
    values = np.load(stream, allow_pickle=False)

    if not isinstance(values, np.ndarray) or stream.read(1):

        raise ValueError("Invalid inline specification array.")

    return values


def encode_spec(spec: RunSpec) -> Json:
    """
    Encodes one scientific specification within the indexed record byte limit.
    """

    return encode(spec, encode_array)


def decode_spec(value: object) -> RunSpec:
    """
    Restores an authenticated specification without opening numerical input paths.
    """

    encoded: Json = json.loads(json.dumps(value))
    spec = decode(encoded, decode_array)

    if not isinstance(spec, RunSpec):

        raise ValueError("Execution descriptor requires a scientific RunSpec.")

    return spec
