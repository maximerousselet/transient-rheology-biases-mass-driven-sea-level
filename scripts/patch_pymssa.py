"""
Applies the approved, checksum-pinned layout fix to the installed pymssa dependency.
"""

import hashlib
from importlib.metadata import distribution
from pathlib import Path

SOURCE_SHA256 = "e6b1168023869bafc92757edf8a8e04298b44889e78b9e4174fb5c04579585ed"
ORIGINAL = b"    U_r = left_singular_vectors[:, rank:rank+1]"
REPLACEMENT = b"    U_r = np.ascontiguousarray(left_singular_vectors[:, rank:rank+1])"


def patch_source(path: Path) -> None:
    """
    Patches only the pinned source, accepting an already patched installation unchanged.
    """

    source = path.read_bytes()
    original = source.replace(REPLACEMENT, ORIGINAL)

    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:

        raise ValueError("Installed pymssa source differs from the approved revision.")

    patched = original.replace(ORIGINAL, REPLACEMENT)

    if source != patched:

        path.write_bytes(patched)


if __name__ == "__main__":

    patch_source(Path(str(distribution("pymssa").locate_file("pymssa/optimized.py"))))
