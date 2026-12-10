"""
Writes optional reference-run diagnostics without using exported arrays as computational storage.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .contracts import BatchPolicy
from .histories import PreparedHistory, history_batches, history_column
from .packing import batch_slices, mode_indices
from .products import payload_digest
from .responses import PreparedResponse
from .spectral import forward_block
from .study_records import atomic_json

__all__ = ["IntermediateWriter"]


@dataclass
class IntermediateWriter:
    """
    Exports bounded complete histories for each trial and trial-independent signed responses once.
    """

    root: Path
    prepared: PreparedHistory
    source: PreparedResponse
    batches: BatchPolicy

    def __post_init__(self) -> None:
        """
        Creates an exclusive attempt-owned directory and records axes and scientific identity.
        """

        self.root.mkdir(parents=True, exist_ok=False)
        geometry = self.prepared.geometry
        np.savez(
            self.root / "axes.npz",
            seconds=geometry.seconds,
            frequency_hz=np.fft.fftfreq(geometry.sample_count, geometry.time_step_seconds),
            modes=mode_indices(self.prepared.spec.settings.spatial.harmonic_limit),
        )
        atomic_json(
            self.root / "metadata.json",
            {
                "schema": "load.intermediates/v1",
                "scientific_identity": payload_digest(self.prepared.spec),
                "origin": geometry.origin,
                "history_units": "mm",
                "fft": "numpy.fft.fft; negative exponent; no normalization; index origin",
                "modes": "columns cs (0=C, 1=S), degree, order; half-open batch bounds",
                "response": "dimensionless; signed nonzero Hz; no DC extrapolation",
                "response_dimensions": ["frequency", "degree", "boundary", "component"],
                "scalar": (
                    "unit contemporary trend template; "
                    "historical scaling / denominator; units yr"
                ),
                "role": "optional diagnostics; never read by the numerical pipeline",
            },
        )
        self.write_response()

    def write_response(self) -> None:
        """
        Writes all interpolated nonzero frequencies and their Hermitian partners in bounded files.
        """

        geometry = self.prepared.geometry
        directory = self.root / "love_numbers"
        directory.mkdir()

        for index, block in enumerate(
            batch_slices(len(geometry.frequencies) - 1, self.batches.frequency_width)
        ):

            batch = self.source.batch(geometry.frequencies[1:][block])
            positive = batch.values.values
            np.savez(
                directory / f"batch-{index:06d}.npz",
                frequency_hz=np.concatenate((batch.values.frequency, -batch.values.frequency)),
                values=np.concatenate((positive, positive.conj())),
                degree=batch.values.degree.values,
                boundary=np.asarray(batch.values.boundary.values, dtype=str),
                component=np.asarray(batch.values.component.values, dtype=str),
                elastic=batch.elastic_values.values,
            )

    def write_trial(self, trial: int, denominator: float) -> None:
        """
        Saves fresh original-input histories before corrections, including rejected trials.
        """

        directory = self.root / f"trial-{trial:03d}"
        directory.mkdir()
        atomic_json(directory / "normalization.json", {"trial": trial, "denominator": denominator})
        scaling = self.prepared.scaling
        scalar = history_column(
            replace(
                self.prepared,
                spec=replace(self.prepared.spec, mode="trend"),
                trend=np.ones(1, np.float32),
            ),
            denominator,
            0,
            float(scaling.scalar[-1] / (scaling.source_slope * denominator)),
        )
        centre = len(scalar) // 2
        scalar[centre] = 0
        scalar[centre + 1 :] = -scalar[:centre][::-1]
        np.savez(directory / "scalar.npz", values=scalar, spectrum=np.fft.fft(scalar))

        for batch in history_batches(self.prepared, denominator, self.batches.harmonic_width):

            positive = forward_block(
                batch.values, self.prepared.geometry, self.batches.harmonic_width
            )
            np.savez(
                directory / f"harmonics-{batch.start:06d}-{batch.stop:06d}.npz",
                start=batch.start,
                stop=batch.stop,
                values=batch.values,
                spectrum=np.concatenate((positive, positive[1:][::-1].conj())),
            )
