"""
Checks reproducible dependency patching and rejection of unexpected upstream source.
"""

from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from pymssa.optimized import elementary_matrix_at_rank
from pytest import mark, raises

from patch_pymssa import ORIGINAL, REPLACEMENT, patch_source


@mark.parametrize("already_patched", [False, True])
def test_pinned_patch(tmp_path: Path, already_patched: bool) -> None:
    """
    Accepts the pinned base and patched source, then leaves repeated applications untouched.
    """

    installed = Path(str(distribution("pymssa").locate_file("pymssa/optimized.py"))).read_bytes()
    original = installed.replace(REPLACEMENT, ORIGINAL)
    expected = original.replace(ORIGINAL, REPLACEMENT)
    path = tmp_path / "optimized.py"
    path.write_bytes(expected if already_patched else original)
    patch_source(path)
    assert path.read_bytes() == expected
    modified = path.stat().st_mtime_ns
    patch_source(path)
    assert path.stat().st_mtime_ns == modified


def test_unknown_source(tmp_path: Path) -> None:
    """
    Preserves unexpected installed source rather than applying an unreviewed patch.
    """

    path = tmp_path / "optimized.py"
    path.write_bytes(ORIGINAL)

    with raises(ValueError, match="approved revision"):

        patch_source(path)

    assert path.read_bytes() == ORIGINAL


def test_elementary_matrix() -> None:
    """
    Preserves the original two-dot reconstruction for a noncontiguous singular-vector slice.
    """

    generator = np.random.default_rng(42)
    trajectory = generator.normal(size=(10, 20))
    vectors = generator.normal(size=(10, 5))

    for rank in range(vectors.shape[1]):

        vector = vectors[:, rank : rank + 1]
        expected = np.dot(np.dot(vector, vector.T), trajectory)
        actual = elementary_matrix_at_rank(trajectory, vectors, rank)
        np.testing.assert_array_equal(actual, expected)
