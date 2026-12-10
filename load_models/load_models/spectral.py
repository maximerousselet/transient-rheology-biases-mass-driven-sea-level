"""
Provides odd-record single-precision Fourier geometry and bounded harmonic transforms.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FourierGeometry",
    "SamplingPlan",
    "forward_block",
    "inverse_block",
    "sample_block",
    "historical_trend",
    "OwnedSpectrum",
]


@dataclass(frozen=True)
class FourierGeometry:
    """
    Defines the complete odd record in physical seconds relative to an explicit origin.
    """

    sample_count: int
    time_step_seconds: float
    first_seconds: float
    origin: str
    physical_forward_count: int
    bridge_intervals: int
    physical_bounds_seconds: tuple[float, float]

    def __post_init__(self) -> None:
        """
        Rejects ambiguous extension lengths and invalid physical metadata.
        """

        if self.sample_count < 3 or self.sample_count % 2 != 1 or self.physical_forward_count < 2:

            raise ValueError("Invalid odd-record Fourier sample counts.")

        if (
            self.bridge_intervals < 2
            or self.bridge_intervals % 2 != 0
            or self.sample_count != 2 * self.physical_forward_count + self.bridge_intervals - 1
        ):

            raise ValueError("Invalid odd-record extension geometry.")

        if (
            not np.isfinite(self.time_step_seconds)
            or self.time_step_seconds <= 0
            or not np.isfinite(self.first_seconds)
            or not self.origin
        ):

            raise ValueError("Invalid Fourier step or origin.")

        if (
            not np.isfinite(self.physical_bounds_seconds).all()
            or self.physical_bounds_seconds[0] >= self.physical_bounds_seconds[1]
        ):

            raise ValueError("Invalid odd-record Fourier geometry or physical bounds.")

    @property
    def frequencies(self) -> np.ndarray:
        """
        Returns float64 DC and positive frequencies in Hz, without a Nyquist slot.
        """

        return np.fft.rfftfreq(self.sample_count, self.time_step_seconds)

    @property
    def seconds(self) -> np.ndarray:
        """
        Returns full-record physical-second coordinates without a scientific payload.
        """

        return self.first_seconds + np.arange(self.sample_count) * self.time_step_seconds


@dataclass(frozen=True)
class SamplingPlan:
    """
    Holds small borrowed date mappings; callers preserve arrays as immutable metadata.
    """

    dates: np.ndarray
    left_index: np.ndarray
    right_weight: np.ndarray

    def validate(self, geometry: FourierGeometry) -> None:
        """
        Requires ordered Gregorian dates and interpolation wholly within forward support.
        """

        if (
            self.dates.ndim != 1
            or not np.issubdtype(self.dates.dtype, np.datetime64)
            or np.isnat(self.dates).any()
            or not np.all(np.diff(self.dates) > np.timedelta64(0, "s"))
        ):

            raise ValueError("Invalid Gregorian sampling dates.")

        if (
            self.left_index.shape != self.dates.shape
            or self.left_index.dtype.kind not in "iu"
            or self.right_weight.shape != self.dates.shape
            or not np.isfinite(self.right_weight).all()
            or np.any((self.right_weight < 0) | (self.right_weight > 1))
        ):

            raise ValueError("Invalid date sampling weights or index types.")

        if np.any((self.left_index < 0) | (self.left_index + 1 >= geometry.physical_forward_count)):

            raise ValueError("Invalid date sampling plan or forward-record support.")

        elapsed = (self.dates - np.datetime64(geometry.origin, "s")) / np.timedelta64(1, "s")
        mapped = (
            geometry.first_seconds
            + (self.left_index + self.right_weight) * geometry.time_step_seconds
        )

        if not np.allclose(elapsed, mapped, rtol=0, atol=1e-6):

            raise ValueError("Sampling dates disagree with the physical-second mapping.")


def forward_block(values: np.ndarray, geometry: FourierGeometry, max_modes: int) -> np.ndarray:
    """
    Transforms a borrowed (N, bounded modes) real block with the negative-exponent convention.
    """

    if (
        values.ndim != 2
        or values.shape[0] != geometry.sample_count
        or not 0 < values.shape[1] <= max_modes
        or values.dtype != np.dtype("float32")
        or not np.isfinite(values).all()
    ):

        raise ValueError("Forward FFT requires a finite float32 full-record harmonic batch.")

    result = np.fft.rfft(values, axis=0)

    if result.dtype != np.dtype("complex64"):

        raise RuntimeError("Installed FFT must preserve single precision.")

    return result


def inverse_block(values: np.ndarray, geometry: FourierGeometry, max_modes: int) -> np.ndarray:
    """
    Reconstructs exactly N samples from a borrowed bounded positive spectrum with real DC.
    """

    if (
        values.ndim != 2
        or values.shape[0] != geometry.sample_count // 2 + 1
        or not 0 < values.shape[1] <= max_modes
        or values.dtype != np.dtype("complex64")
        or not np.isfinite(values).all()
    ):

        raise ValueError("Inverse FFT requires complex64 positive frequencies with real DC.")

    if np.any(values[0].imag != 0):

        raise ValueError("Inverse FFT requires real DC.")

    result = np.fft.irfft(values, n=geometry.sample_count, axis=0)

    if result.dtype != np.dtype("float32"):

        raise RuntimeError("Installed FFT must preserve single precision.")

    return result


def sample_block(values: np.ndarray, plan: SamplingPlan, geometry: FourierGeometry) -> np.ndarray:
    """
    Extracts exact mesh nodes or interpolates reconstructed values at requested dates.
    """

    plan.validate(geometry)

    if values.ndim != 2 or len(values) != geometry.sample_count or values.dtype != np.float32:

        raise ValueError("Sampling requires a full-record float32 batch.")

    if not np.any(plan.right_weight):

        return values[plan.left_index]

    weight = plan.right_weight.astype(np.float32)[:, None]
    return values[plan.left_index] * (np.float32(1) - weight) + values[plan.left_index + 1] * weight


def historical_trend(values: np.ndarray, decimal_years: np.ndarray) -> np.ndarray:
    """
    Reduces a historical-date batch to mm/year slopes with float64 scalar accumulation.
    """

    if (
        values.ndim != 2
        or values.dtype != np.float32
        or decimal_years.shape != (len(values),)
        or len(values) < 2
    ):

        raise ValueError("Historical trends require float32 fields matching at least two years.")

    if (
        not np.isfinite(values).all()
        or not np.isfinite(decimal_years).all()
        or not np.all(np.diff(decimal_years) > 0)
    ):

        raise ValueError("Historical trends require finite increasing years and float32 fields.")

    centered = decimal_years - decimal_years.mean()
    return np.einsum("t,tm->m", centered, values, dtype=np.float64) / np.dot(centered, centered)


@dataclass
class OwnedSpectrum:
    """
    Owns an explicitly transferred workspace; take invalidates this holder without copying.
    """

    values: np.ndarray | None

    @classmethod
    def allocate(cls, geometry: FourierGeometry, harmonic_limit: int) -> "OwnedSpectrum":
        """
        Allocates one packed positive spectrum; sources never become owned implicitly.
        """

        if harmonic_limit < 0:

            raise ValueError("Harmonic limit must be nonnegative.")

        return cls(
            np.empty(
                (geometry.sample_count // 2 + 1, (harmonic_limit + 1) ** 2),
                np.complex64,
            )
        )

    def take(self) -> np.ndarray:
        """
        Transfers the buffer exactly once; aliases remain the caller's explicit responsibility.
        """

        if self.values is None:

            raise ValueError("Workspace ownership has already been transferred.")

        result = self.values
        self.values = None
        return result
