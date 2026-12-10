"""
Checks shared extension alignment, odd bridges and unchanged default sampling.
"""

import numpy as np
import pytest

from symbolic_base_models.signal import (
    build_steady_state_regime_signal,
    make_antisymmetric,
    pad_signal,
)


@pytest.mark.parametrize("step", [1.0, 1 / 12, 1 / 365.25])
def test_signal_alignment(step: float) -> None:
    """
    Reproduces the former daily floating-arange length mismatch and verifies symmetry.
    """

    time = 1900 + np.arange(20) * step
    values = np.arange(20, dtype=float)
    start, dates, extended = build_steady_state_regime_signal(time, values, 24, 5, odd_length=True)
    assert len(dates) == len(extended)
    assert len(extended) % 2 == 1
    np.testing.assert_allclose(extended + extended[::-1], 0, atol=1e-13)
    np.testing.assert_array_equal(extended[start : start + len(values)], values)
    np.testing.assert_allclose(np.diff(dates), time[1] - time[0], rtol=1e-8)


def test_default_signal_compatibility() -> None:
    """
    Preserves the historical default bridge rounding and ALNA's signal start index.
    """

    time = np.arange(1900, 1920, dtype=float)
    values = np.arange(20, dtype=float)
    start, dates, extended = build_steady_state_regime_signal(time, values, 24, 5)
    expected = make_antisymmetric(pad_signal(values, 24), 5)
    assert start == 24
    np.testing.assert_array_equal(extended, expected)
    assert len(dates) == len(expected)


def test_invalid_sampling() -> None:
    """
    Rejects an irregular physical axis rather than silently assigning FFT frequencies.
    """

    with pytest.raises(ValueError, match="uniformly"):

        build_steady_state_regime_signal(np.array([0.0, 1.0, 3.0]), np.ones(3), 2, 2)
