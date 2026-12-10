"""
Usefull functions to manipulate Fourier transforms of steady-state regime signals.
"""

from dataclasses import dataclass

from numpy import allclose, arange, ceil, concatenate, isfinite, linspace, ndarray, zeros_like
from scipy.interpolate import BarycentricInterpolator


@dataclass
class SteadyStateSignalParameters:
    """
    To describe a "plateau + main signal + anti-symetric + plateau" signal.
    """

    cubic_spline_length: float = 50.0
    plateau_length: float = 500.0


def cubic_spline_connection(
    signal_1: ndarray, signal_2: ndarray, cubic_spline_length: int
) -> ndarray:
    """
    Connect two signals with a spline of num_points points.
    """

    t = linspace(start=0, stop=1, num=cubic_spline_length + 1)
    h00 = (
        2 * t**3 - 3 * t**2 + 1
    )  # Hermite polynomial with h00(0)=1, h00(1)=0, h00'(0)=0, h00'(1)=0.
    h01 = -2 * t**3 + 3 * t**2  # Hermite polynomial with h01(0)=0, h01(1)=1, h01'(0)=0, h01'(1)=0.
    bridge = h00 * signal_1[-1] + h01 * signal_2[0]

    return concatenate([signal_1, bridge[1:-1], signal_2])


def make_antisymmetric(signal: ndarray, cubic_spline_length: int) -> ndarray:
    """
    Returns an anti-symmetric signal connected via cubic spline.
    """

    return cubic_spline_connection(
        signal_1=signal, signal_2=-signal[::-1], cubic_spline_length=cubic_spline_length
    )


def pad_signal(signal: ndarray, plateau_length: int) -> ndarray:
    """
    Pad signal with zeros.
    """

    return concatenate(([0] * plateau_length, signal))


def build_steady_state_regime_signal(
    t: ndarray,
    signal: ndarray,
    plateau_length: float,
    cubic_spline_length: float,
    *,
    odd_length: bool = False,
) -> tuple[int, ndarray, ndarray]:
    """
    Builds aligned samples, optionally rounding the bridge up to an even interval count.
    """

    if t.ndim != 1 or signal.ndim != 1 or len(t) != len(signal) or len(t) < 2:

        raise ValueError("Require finite aligned samples and valid extension durations.")

    if not isfinite(t).all() or not isfinite(signal).all():

        raise ValueError("Signal and time samples must be finite.")

    if (
        not isfinite(plateau_length)
        or not isfinite(cubic_spline_length)
        or plateau_length < 0
        or cubic_spline_length <= 0
    ):

        raise ValueError("Require finite nonnegative padding and a positive bridge.")

    time_step = t[1] - t[0]

    if time_step <= 0 or not allclose(t[1:] - t[:-1], time_step, rtol=1e-8, atol=0):

        raise ValueError("Time samples must be uniformly increasing.")

    plateau_length_in_samples = int(plateau_length / time_step)
    cubic_spline_length_in_samples = int(cubic_spline_length / time_step)

    if odd_length:

        cubic_spline_length_in_samples = max(2, int(ceil(cubic_spline_length / time_step)))
        cubic_spline_length_in_samples += cubic_spline_length_in_samples % 2

    if cubic_spline_length_in_samples < 1:

        raise ValueError("The bridge must span at least one sampling interval.")

    extended = make_antisymmetric(
        signal=pad_signal(signal=signal, plateau_length=plateau_length_in_samples),
        cubic_spline_length=cubic_spline_length_in_samples,
    )
    dates = t[0] + (arange(len(extended)) - plateau_length_in_samples) * time_step
    return plateau_length_in_samples, dates, extended


def lagrange_order4(x: ndarray, y: ndarray, new_x: ndarray) -> ndarray:
    """
    Order-4 Lagrange interpolation (5-point) with automatic selection.
    Assumes ordered x and new_x arrays.
    """

    n = len(x)
    new_y = zeros_like(a=new_x, dtype=float)
    i = 0

    for j, nx in enumerate(new_x):

        while i + 1 < n and x[i + 1] <= nx:

            i += 1

        idx_start = i - 2
        idx_end = idx_start + 5

        if idx_start < 0:

            idx_start = 0
            idx_end = 5

        if idx_end > n:

            idx_end = n
            idx_start = n - 5

        idx_start = max(idx_start, 0)
        x_window = x[idx_start:idx_end]
        y_window = y[idx_start:idx_end]
        poly = BarycentricInterpolator(x_window, y_window)
        new_y[j] = poly(nx)

    return new_y
