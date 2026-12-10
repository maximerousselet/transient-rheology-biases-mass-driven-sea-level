"""Optional MSSA restart storage for trusted, locally created run directories."""

# MSSA restart: this entire module is new; see MSSA_RESTART.md.
import os
import pickle
import time
from contextvars import ContextVar
from pathlib import Path

from tqdm.auto import tqdm

# Disabled by default so existing callers retain their execution behaviour.
checkpoint_root: ContextVar[Path | None] = ContextVar("mssa_checkpoint_root", default=None)


def save_checkpoint(path, value):
    """Atomically replaces a local checkpoint after flushing its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checkpoint_stage(name, calculate):
    """Reuses a completed stage when checkpointing is enabled."""
    root = checkpoint_root.get()
    if root is None:
        return calculate()
    path = Path(root) / f"{name}.pickle"
    if path.exists():
        with path.open("rb") as stream:
            return pickle.load(stream)
    result = calculate()
    save_checkpoint(path, result)
    return result


def checkpoint_cells(name, cells, grids, mask, description):
    """Restores completed cells and saves arrays every five minutes and at stage completion."""
    root = checkpoint_root.get()
    path = None if root is None else Path(root) / f"{name}.pickle"
    completed = 0
    if path is not None and path.exists():
        with path.open("rb") as stream:
            completed, values, saved_mask = pickle.load(stream)
        if len(values) != len(grids) or not 0 <= completed <= len(cells):
            raise ValueError("Invalid MSSA checkpoint dimensions.")
        for grid, value in zip(grids, values):
            if grid.data.shape != value.shape:
                raise ValueError("Invalid MSSA checkpoint array shape.")
            grid.data.values[...] = value
        if mask is not None:
            if saved_mask is None or saved_mask.shape != mask.shape:
                raise ValueError("Invalid MSSA checkpoint mask shape.")
            mask[...] = saved_mask
    saved_at = time.monotonic()
    with tqdm(total=len(cells), initial=completed, desc=description, smoothing=0) as progress:
        for index in range(completed, len(cells)):
            yield cells[index]
            progress.update(1)
            if path is not None and (time.monotonic() - saved_at >= 300 or index + 1 == len(cells)):
                save_checkpoint(path, (index + 1, [grid.data.values for grid in grids], mask))
                saved_at = time.monotonic()
