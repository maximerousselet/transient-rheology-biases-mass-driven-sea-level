"""
Prepares immutable complex64 Love numbers once on an exact positive FFT frequency grid.
"""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from .contracts import ModelSelection, ResponseBatch
from .love_numbers import response_batches
from .response_io import BOUNDARIES, COMPONENTS, REFERENCE_FRAME
from .spectral import FourierGeometry

__all__ = ["PreparedResponse", "prepare_response"]


@dataclass(frozen=True)
class PreparedResponse:
    """
    Owns one immutable response table, shared by all consumers and normalization trials.
    """

    selection: ModelSelection
    frequencies: np.ndarray
    degrees: np.ndarray
    values: np.ndarray
    elastic: np.ndarray

    def __post_init__(self) -> None:
        """
        Validates scientific payloads once and prevents consumers from modifying shared buffers.
        """

        if any(
            (
                self.selection.reference_frame != REFERENCE_FRAME,
                not self.selection.elastic_reference.elastic,
                self.frequencies.ndim != 1,
                self.frequencies.size == 0,
                not np.isfinite(self.frequencies).all(),
                np.any(self.frequencies <= 0),
                np.any(np.diff(self.frequencies) <= 0),
                not np.array_equal(self.degrees, np.arange(1, len(self.degrees) + 1)),
                len(self.degrees) < 2,
                self.values.shape != (len(self.frequencies), len(self.degrees), 3, 3),
                self.elastic.shape != (len(self.degrees), 3, 3),
                self.values.dtype != np.complex64,
                self.elastic.dtype != np.complex64,
                not np.isfinite(self.values).all(),
                not np.isfinite(self.elastic).all(),
            )
        ):

            raise ValueError(
                "Prepared responses require exact positive Hz and finite complex64 values."
            )

        for values in (self.frequencies, self.degrees, self.values, self.elastic):

            values.setflags(write=False)

    def validate_grid(
        self, selection: ModelSelection, geometry: FourierGeometry, limit: int
    ) -> None:
        """
        Rejects a different model, Fourier grid or degree inventory without interpolating again.
        """

        if (
            self.selection != selection
            or not np.array_equal(self.frequencies, geometry.frequencies[1:])
            or not np.array_equal(self.degrees, np.arange(1, limit + 1))
        ):

            raise ValueError("Prepared response model, FFT grid or harmonic limit does not match.")

    def batch(self, frequencies: np.ndarray) -> ResponseBatch:
        """
        Returns a read-only contiguous frequency slice with no interpolation or precision changes.
        """

        if frequencies.ndim != 1 or frequencies.size == 0:

            raise ValueError("Prepared response requests require a nonempty frequency vector.")

        start = int(np.searchsorted(self.frequencies, frequencies[0]))
        section = slice(start, start + len(frequencies))

        if not np.array_equal(self.frequencies[section], frequencies):

            raise ValueError("Requested frequencies must be an exact contiguous prepared slice.")

        coordinates = {"degree": self.degrees, "boundary": BOUNDARIES, "component": COMPONENTS}
        values = xr.DataArray(
            self.values[section],
            dims=("frequency", "degree", "boundary", "component"),
            coords={"frequency": frequencies, **coordinates},
            attrs={"units": "1"},
        )
        values.frequency.attrs["units"] = "Hz"
        elastic = xr.DataArray(
            self.elastic,
            dims=("degree", "boundary", "component"),
            coords=coordinates,
            attrs={"units": "1"},
        )
        return ResponseBatch(
            values, elastic, xr.Dataset(attrs={"prepared_response": True}), self.selection
        )


def prepare_response(
    source: xr.Dataset,
    selection: ModelSelection,
    geometry: FourierGeometry,
    limit: int,
    frequency_width: int = 512,
) -> PreparedResponse:
    """
    Interpolates each positive FFT frequency and degree once, retaining only complex64 responses.
    """

    frequencies = geometry.frequencies[1:]
    degrees = np.arange(1, limit + 1)
    values = np.empty((len(frequencies), limit, 3, 3), np.complex64)
    elastic = np.empty((limit, 3, 3), np.complex64)
    start = 0

    for batch in response_batches(
        source,
        selection,
        xr.DataArray(frequencies, dims="frequency", attrs={"units": "Hz"}),
        xr.DataArray(degrees, dims="degree"),
        frequency_width,
    ):

        stop = start + batch.values.sizes["frequency"]
        values[start:stop] = batch.values.values
        elastic[:] = batch.elastic_values.values
        start = stop

    return PreparedResponse(selection, frequencies, degrees, values, elastic)
