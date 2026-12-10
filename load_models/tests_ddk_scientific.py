"""
Checks pinned DDK resources against the upstream serial primitive without writing products.
"""

import hashlib
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from load_models.contracts import EwhReference, InputProvenance
from load_models.harmonics import ewh_stokes_factor
from load_models.leakage import apply_ddk, apply_packed_ddk, load_ddk_kernel
from load_models.packing import pack_block, unpack_block


@pytest.mark.parametrize("level", [5, 7])
@pytest.mark.parametrize("limit", [8, 120])
def test_pinned_serial_compatibility(level: int, limit: int) -> None:
    """
    Verifies orientation, truncation and untouched low degrees using actual pinned kernel bytes.
    """

    module = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")
    assert module.__file__ is not None
    assert (
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        == "fdf841fedf215614f9c548c3d199312269fe8ef5edff6b83b50df38c57e6462a"
    )
    path = Path(module.apply_ddk_filter_dir) / f"DDK{level}.ddk"
    provenance = InputProvenance(
        path,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        path.stat().st_size,
        "DDK",
        "pinned toolbox resource",
        (),
    )
    indices = [(degree, order) for degree in range(limit + 1) for order in range(degree + 1)]
    data = pd.DataFrame(
        np.random.default_rng(2026).normal(size=(len(indices), 2)),
        index=pd.MultiIndex.from_tuples(indices, names=["degree", "order"]),
        columns=["C", "S"],
    )
    data.loc[(slice(None), 0), "S"] = 0
    # The private primitive is used only as a pinned compatibility oracle in this opt-in test.
    expected = getattr(module, "_pool_apply_ddk_filter")(data.copy(), level)
    potential = xr.DataArray(
        [-1.0] + [-0.3 / degree for degree in range(1, limit + 1)],
        dims="degree",
        coords={"degree": np.arange(limit + 1)},
    )
    reference = EwhReference(potential, 6371000, 5514, 1000, provenance, "synthetic")
    payload = xr.DataArray(
        np.zeros((1, 2, limit + 1, limit + 1)),
        dims=("time", "cs", "degree", "order"),
        coords={
            "time": [0.0],
            "cs": ["C", "S"],
            "degree": np.arange(limit + 1),
            "order": np.arange(limit + 1),
        },
        attrs={"units": "mm"},
    )

    for degree, order in indices:

        payload.values[0, :, degree, order] = data.loc[(degree, order)].to_numpy()

    scale = ewh_stokes_factor(reference, payload.degree)
    payload = payload * scale
    payload.attrs = {"units": "mm"}
    filtered = apply_ddk(payload, load_ddk_kernel(provenance, level), reference) / scale
    verify_packed_ddk(payload, load_ddk_kernel(provenance, level), reference, filtered)

    for degree, order in indices:

        np.testing.assert_allclose(
            filtered.values[0, :, degree, order],
            expected.loc[(degree, order)].to_numpy(),
            atol=4e-16,
            rtol=4e-15,
        )


def verify_packed_ddk(
    payload: xr.DataArray, kernel: xr.Dataset, reference: EwhReference, expected: xr.DataArray
) -> None:
    """
    Checks single-precision packed filtering against the independent pinned serial comparison.
    """

    packed = pack_block(payload.values.astype(np.float32), 1)
    compact = unpack_block(
        apply_packed_ddk(packed, kernel, reference, 1), payload.sizes["degree"] - 1, 1
    )
    np.testing.assert_allclose(
        compact / ewh_stokes_factor(reference, payload.degree).values[None, None, :, None],
        expected.values,
        atol=3e-7,
        rtol=3e-6,
    )
    np.testing.assert_array_equal(compact[:, :, :2], payload.values.astype(np.float32)[:, :, :2])
