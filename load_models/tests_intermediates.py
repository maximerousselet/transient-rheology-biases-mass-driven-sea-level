"""
Checks complete reference diagnostic exports from in-memory reconstruction.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from tests_pipeline import compact_case

from load_models.contracts import BatchPolicy
from load_models.pipeline import run_compact_pipeline


@pytest.mark.parametrize("monthly", [False, True])
def test_reference_intermediates(tmp_path: Path, monthly: bool) -> None:
    """
    Checks every fresh trial's complete history/FFT and signed interpolated Love numbers.
    """

    spec, inputs, source, kernel = compact_case(tmp_path, monthly)
    spec = replace(spec, settings=replace(spec.settings, initial_normalization=2))
    destination = tmp_path / "intermediates"
    result = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17), destination)
    baseline = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    xr.testing.assert_identical(result.payload.fields, baseline.payload.fields)
    assert len(result.normalization.steps) >= 2
    assert len(list(destination.glob("trial-*"))) == len(result.normalization.steps)

    for trial in sorted(destination.glob("trial-*")):

        for path in trial.glob("harmonics-*.npz"):

            with np.load(path, allow_pickle=False) as saved:

                values = np.asarray(saved["values"])
                np.testing.assert_array_equal(values, -values[::-1])
                assert values.shape[0] == result.geometry.sample_count
                np.testing.assert_allclose(saved["spectrum"], np.fft.fft(values, axis=0), atol=1e-4)

    for path in (destination / "love_numbers").glob("*.npz"):

        with np.load(path, allow_pickle=False) as saved:

            frequencies = np.asarray(saved["frequency_hz"])
            values = np.asarray(saved["values"])
            half = len(frequencies) // 2
            np.testing.assert_array_equal(frequencies[half:], -frequencies[:half])
            np.testing.assert_array_equal(values[half:], values[:half].conj())
            assert values.dtype == np.complex64
