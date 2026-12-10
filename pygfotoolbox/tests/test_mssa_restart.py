"""Checks interrupted MSSA cell work and atomic stage storage using local synthetic arrays."""

# MSSA restart: this entire test module is new; see MSSA_RESTART.md.
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from pyGFOToolbox.processing.mssa_checkpoint import (
    checkpoint_cells,
    checkpoint_root,
    checkpoint_stage,
)


def test_interrupted_cells(tmp_path: Path) -> None:
    """
    Restores data and outlier flags, then skips cells already saved before interruption.
    """

    original = np.arange(12, dtype=float).reshape(3, 2, 2)
    grid = SimpleNamespace(data=xr.DataArray(original.copy()))
    mask = np.zeros((1, 3, 2, 2), dtype=bool)
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    token = checkpoint_root.set(tmp_path)

    try:

        with (
            patch(
                "pyGFOToolbox.processing.mssa_checkpoint.time.monotonic",
                side_effect=[0, 301, 302, 603, 604],
            ),
            pytest.raises(RuntimeError),
        ):

            for index, (i, j) in enumerate(checkpoint_cells("test", cells, [grid], mask, "test")):

                if index == 2:

                    raise RuntimeError("Simulated interruption.")

                grid.data.values[:, i, j] += 100
                mask[:, :, i, j] = True

        restored = SimpleNamespace(data=xr.DataArray(original.copy()))
        restored_mask = np.zeros_like(mask)
        remaining = []

        for i, j in checkpoint_cells("test", cells, [restored], restored_mask, "resume"):

            remaining.append((i, j))
            restored.data.values[:, i, j] += 100
            restored_mask[:, :, i, j] = True

        assert remaining == cells[2:]
        np.testing.assert_array_equal(restored.data.values, original + 100)
        assert restored_mask.all()
        assert not list(tmp_path.glob("*.partial"))
        assert list(checkpoint_cells("test", cells, [restored], restored_mask, "complete")) == []

    finally:

        checkpoint_root.reset(token)


def test_atomic_stage_failure(tmp_path: Path) -> None:
    """
    A failed replacement leaves the previous complete stage readable.
    """

    token = checkpoint_root.set(tmp_path)

    try:

        assert checkpoint_stage("stage", lambda: [1, 2]) == [1, 2]

        with patch.object(Path, "replace", side_effect=OSError("Interrupted write.")):

            from pyGFOToolbox.processing.mssa_checkpoint import save_checkpoint

            with pytest.raises(OSError):

                save_checkpoint(tmp_path / "stage.pickle", [3, 4])

        assert checkpoint_stage("stage", lambda: pytest.fail("Stage repeated.")) == [
            1,
            2,
        ]

    finally:

        checkpoint_root.reset(token)


@pytest.mark.parametrize("stage", ["outliers", "interpolation", "filter"])
def test_numerical_resume(tmp_path: Path, stage: str) -> None:
    """
    Compares interrupted and uninterrupted scientific loops on a small synthetic grid.
    """

    import datetime as dt

    from pyGFOToolbox import GRACECollectionGrid
    from pyGFOToolbox.processing.filter import apply_mssa_filter
    from pyGFOToolbox.processing.interp.interpolation_mssa import (
        _interp_mssa_inner,
        _sigma_mssa_filter_inner,
    )
    from pyGFOToolbox.processing.mssa_checkpoint import save_checkpoint

    grid = GRACECollectionGrid()
    dates = [dt.date(2000 + index // 12, index % 12 + 1, 15) for index in range(30)]
    grid.data = xr.DataArray(
        np.random.default_rng(42).normal(size=(30, 2, 2)),
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": [45, -45], "lon": [-90, 90]},
    )
    grid.interpolated_date = dates[3:5]
    grid.update()
    functions = {
        "outliers": lambda: _sigma_mssa_filter_inner([grid], 5, 2, 3),
        "interpolation": lambda: _interp_mssa_inner([grid], 5, 2),
        "filter": lambda: apply_mssa_filter([grid], 5, 2, 1, 1),
    }
    expected = functions[stage]()
    token = checkpoint_root.set(tmp_path)

    def interrupt_after_save(path, value):
        save_checkpoint(path, value)
        raise RuntimeError("Interrupted after checkpoint.")

    try:
        with (
            patch(
                "pyGFOToolbox.processing.mssa_checkpoint.time.monotonic",
                side_effect=[0, 301],
            ),
            patch(
                "pyGFOToolbox.processing.mssa_checkpoint.save_checkpoint",
                side_effect=interrupt_after_save,
            ),
            pytest.raises(RuntimeError),
        ):
            functions[stage]()
        actual = functions[stage]()
        np.testing.assert_array_equal(actual[0].data.values, expected[0].data.values)
        assert actual[0].processing == expected[0].processing
        if stage == "outliers":
            np.testing.assert_array_equal(actual[0].outliers_date, expected[0].outliers_date)
    finally:
        checkpoint_root.reset(token)
