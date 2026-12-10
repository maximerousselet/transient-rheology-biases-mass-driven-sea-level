"""
Maps bounded rectangular C/S blocks to the versioned square harmonic layout.
"""

from collections.abc import Iterator

import numpy as np

PACKED_LAYOUT = "cs-square-v1"

__all__ = [
    "PACKED_LAYOUT",
    "batch_slices",
    "mode_indices",
    "pack_block",
    "unpack_block",
]


def batch_slices(size: int, width: int) -> Iterator[slice]:
    """
    Yields contiguous half-open slices, including the final short block.
    """

    if size < 0 or width < 1:

        raise ValueError("Batch size must be nonnegative and width must be positive.")

    for start in range(0, size, width):

        yield slice(start, min(start + width, size))


def mode_indices(harmonic_limit: int) -> np.ndarray:
    """
    Returns row-major packed mode lookup columns (cs, degree, order), with C=0 and S=1.
    """

    if harmonic_limit < 0:

        raise ValueError("Harmonic limit must be nonnegative.")

    row, column = np.indices((harmonic_limit + 1, harmonic_limit + 1))
    cosine = row >= column
    return np.stack(
        [
            np.where(cosine, 0, 1),
            np.where(cosine, row, column),
            np.where(cosine, column, row + 1),
        ],
        axis=-1,
    ).reshape(-1, 3)


def pack_block(rectangular: np.ndarray, max_samples: int) -> np.ndarray:
    """
    Copies a caller-bounded (sample, cs, degree, order) block without dropping valid modes.
    """

    if (
        rectangular.ndim != 4
        or rectangular.shape[0] > max_samples
        or rectangular.shape[1] != 2
        or rectangular.shape[2] != rectangular.shape[3]
        or rectangular.shape[2] < 1
    ):

        raise ValueError("Require a bounded square rectangular block with C/S axes.")

    if (
        rectangular.dtype not in (np.dtype("float32"), np.dtype("complex64"))
        or not np.isfinite(rectangular).all()
    ):

        raise ValueError("Require a finite bounded float32/complex64 rectangular block.")

    invalid = np.triu_indices(rectangular.shape[2], 1)

    if np.any(rectangular[:, :, invalid[0], invalid[1]]) or np.any(rectangular[:, 1, :, 0]):

        raise ValueError("Structural harmonic zeros must be exactly zero.")

    cs, degree, order = mode_indices(rectangular.shape[2] - 1).T
    return rectangular[:, cs, degree, order]


def unpack_block(packed: np.ndarray, harmonic_limit: int, max_samples: int) -> np.ndarray:
    """
    Allocates only a caller-bounded rectangular spatial block, preserving payload dtype.
    """

    indices = mode_indices(harmonic_limit)

    if (
        packed.ndim != 2
        or packed.shape[0] > max_samples
        or packed.shape[1] != len(indices)
        or packed.dtype not in (np.dtype("float32"), np.dtype("complex64"))
        or not np.isfinite(packed).all()
    ):

        raise ValueError("Require a finite bounded float32/complex64 packed block.")

    result = np.zeros((len(packed), 2, harmonic_limit + 1, harmonic_limit + 1), dtype=packed.dtype)
    cs, degree, order = indices.T
    result[:, cs, degree, order] = packed
    return result
