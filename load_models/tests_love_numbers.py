"""
Exercises pinned response loading, ragged interpolation and phase-sensitive load ratios.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.contracts import InputProvenance, ModelSelection, ResponseSource
from load_models.love_numbers import (
    interpolate_response,
    load_response,
    reestimation_ratio,
    response_batches,
)
from load_models.response_io import REFERENCE_FRAME


def pinned(path: Path, content: object) -> InputProvenance:
    """
    Writes temporary synthetic input and freezes its exact identity.
    """

    data = json.dumps(content).encode()
    path.write_bytes(data)

    return InputProvenance(
        path.resolve(),
        hashlib.sha256(data).hexdigest(),
        len(data),
        "test",
        "synthetic",
        (),
    )


def selection_fixture(directory: Path, elastic_response: bool = False) -> ModelSelection:
    """
    Creates ragged samples linear in degree and log Hz, with known complex phase.
    """

    sources = []

    for name, elastic in (("response", elastic_response), ("elastic", True)):

        periods = {"1": [1, 10, 100], "2": [1, 100], "4": [2, 20, 200]}
        real = {}
        imag = {}

        for key, years in periods.items():

            degree = int(key)
            frequencies = 1 / (np.array(years) * 31557600)
            values = np.zeros((len(years), 3, 3), dtype=np.complex128)
            values[:, 0, 0] = degree + (0 if elastic else (2 + 3j) * np.log(frequencies))
            values[:, 0, 1] = 0.2 * degree

            if degree != 1:

                values[:, 0, 2] = -0.2 if elastic else -0.3 + 0.1j
                values[:, 1:, :] = 0.5

            real[key] = values.real.tolist()
            imag[key] = values.imag.tolist()

        model = {
            "solid_earth_parameters": {
                "model": {
                    "component_parameters": {
                        "viscous_component": not elastic,
                        "transient_component": False,
                    }
                }
            },
            "love_numbers": {"real": real, "imag": imag},
        }
        sources.append(
            ResponseSource(
                pinned(directory / f"{name}.json", model),
                pinned(directory / f"{name}_periods.json", periods),
                "Synthetic samples generated together in this fixture.",
                elastic,
            )
        )

    return ModelSelection(sources[0], sources[1], REFERENCE_FRAME)


def requested(periods: tuple[float, ...] = (20, 10)) -> xr.DataArray:
    """
    Returns positive increasing test frequencies in Hz.
    """

    values = 1 / (np.array(periods) * 31557600)

    return xr.DataArray(values, dims="frequency", attrs={"units": "Hz"})


def test_interpolation_and_ratio(tmp_path: Path) -> None:
    """
    Recovers withheld analytic samples including interpolated degree and complex phase.
    """

    selection = selection_fixture(tmp_path)
    source = load_response(selection)
    original = source.copy(deep=True)
    frequencies = requested()
    response = interpolate_response(
        source, selection, frequencies, xr.DataArray([1, 2, 3, 4], dims="degree")
    )
    expected = np.arange(1, 5)[None, :] + (2 + 3j) * np.log(frequencies.values[:, None])
    np.testing.assert_allclose(
        response.values.sel(boundary="load", component="h"), expected, atol=3e-14
    )
    np.testing.assert_allclose(reestimation_ratio(response).sel(degree=3), 0.8 / (0.7 + 0.1j))
    np.testing.assert_array_equal(reestimation_ratio(response).sel(degree=1), 1)
    xr.testing.assert_identical(source, original)
    assert response.coverage.sample_frequency_hz.shape == (2, 4, 2, 2)
    assert response.coverage.attrs["direct_sample_comparison"] == "not performed"


def test_phase_conjugacy(tmp_path: Path) -> None:
    """
    Retains the positive response phase and conjugate negative-frequency reconstruction.
    """

    selection = selection_fixture(tmp_path)
    response = interpolate_response(
        load_response(selection),
        selection,
        requested(),
        xr.DataArray([2], dims="degree"),
    )
    ratio = complex(reestimation_ratio(response).values[0, 0])
    time = np.arange(9) * 2 * np.pi / 9
    spectrum = np.fft.fft(np.cos(time)).astype(np.complex128)
    spectrum[0] = 0
    spectrum[1] *= ratio
    spectrum[-1] *= ratio.conjugate()
    reconstructed = np.fft.ifft(spectrum)
    np.testing.assert_allclose(
        reconstructed.real,
        ratio.real * np.cos(time) - ratio.imag * np.sin(time),
        atol=1e-15,
    )
    np.testing.assert_allclose(reconstructed.imag, 0, atol=1e-15)


def test_elastic_broadcast(tmp_path: Path) -> None:
    """
    Broadcasts only an explicitly declared elastic response outside its sampled period span.
    """

    selection = selection_fixture(tmp_path, elastic_response=True)
    response = interpolate_response(
        load_response(selection),
        selection,
        requested((1e9, 1e-9)),
        xr.DataArray([1, 2, 3], dims="degree"),
    )
    np.testing.assert_allclose(reestimation_ratio(response), 1)
    assert response.coverage.attrs["elastic_broadcast"]


@pytest.mark.parametrize(
    "periods,degrees",
    [
        ((1000, 500), [2]),
        ((2, 1), [3]),
        ((20, 10), [5]),
        ((20, 10), [0]),
        ((10, 10), [2]),
    ],
)
def test_coverage_failures(tmp_path: Path, periods: tuple[float, ...], degrees: list[int]) -> None:
    """
    Rejects extrapolation, ragged neighbour gaps, degree zero and duplicate frequencies.
    """

    selection = selection_fixture(tmp_path)

    with pytest.raises(ValueError):

        interpolate_response(
            load_response(selection),
            selection,
            requested(periods),
            xr.DataArray(degrees, dims="degree"),
        )


def test_identity_and_hash_failures(tmp_path: Path) -> None:
    """
    Rejects altered bytes, missing evidence and false elastic declarations.
    """

    selection = selection_fixture(tmp_path)

    for source in (
        replace(selection.response, association_evidence=""),
        replace(selection.response, elastic=True),
        replace(selection.response, model=replace(selection.response.model, sha256="0" * 64)),
    ):

        with pytest.raises(ValueError):

            load_response(replace(selection, response=source))

    selection.response.model.path.unlink()

    with pytest.raises(FileNotFoundError):

        load_response(selection)


@pytest.mark.parametrize("mutation", ["period", "frame", "degree_one", "elastic", "index"])
def test_malformed_samples(tmp_path: Path, mutation: str) -> None:
    """
    Rejects invalid scientific samples even after a caller modifies a loaded dataset.
    """

    selection = selection_fixture(tmp_path)
    source = load_response(selection)

    if mutation == "period":

        source.period_years.values[0] = source.period_years.values[1]

    elif mutation == "frame":

        source.attrs["reference_frame"] = "unknown"

    elif mutation == "degree_one":

        source.response.values[0, 1, 0] = 1

    elif mutation == "elastic":

        source.elastic.values[0, 0, 0] += 1j

    else:

        source = source.assign_coords(component=["k", "l", "h"])

    with pytest.raises(ValueError):

        interpolate_response(source, selection, requested(), xr.DataArray([2], dims="degree"))


@pytest.mark.parametrize("value", [-1, -1 + 1e-16j, complex(np.nan, 0), complex(np.inf, 0)])
def test_singular_ratio(tmp_path: Path, value: complex) -> None:
    """
    Rejects singular, numerically singular and nonfinite load responses.
    """

    selection = selection_fixture(tmp_path)
    response = interpolate_response(
        load_response(selection),
        selection,
        requested(),
        xr.DataArray([2], dims="degree"),
    )
    response.values.loc[{"boundary": "load", "component": "k"}] = value

    with pytest.raises(ValueError):

        reestimation_ratio(response)


@pytest.mark.parametrize(
    "mutation",
    ["shape", "missing_degree", "duplicate_period", "flags", "elastic_variation", "nonfinite"],
)
def test_loader_rejects_malformed_bytes(tmp_path: Path, mutation: str) -> None:
    """
    Verifies that correctly hashed but malformed scientific JSON still fails loading.
    """

    selection = selection_fixture(tmp_path)
    model = json.loads(selection.response.model.path.read_bytes())
    periods = json.loads(selection.response.period_table.path.read_bytes())

    if mutation == "shape":

        model["love_numbers"]["imag"]["2"] = [[[0]]]

    elif mutation == "missing_degree":

        for part in ("real", "imag"):

            del model["love_numbers"][part]["1"]

        del periods["1"]

    elif mutation == "duplicate_period":

        periods["2"] = [1, 1]

    elif mutation == "flags":

        model["solid_earth_parameters"]["model"]["component_parameters"][
            "viscous_component"
        ] = "false"

    elif mutation == "elastic_variation":

        model = json.loads(selection.elastic_reference.model.path.read_bytes())
        model["love_numbers"]["real"]["2"][1][0][0] += 1
        selection = replace(selection, response=selection.elastic_reference)

    else:

        model["love_numbers"]["real"]["2"][0][0][0] = float("nan")

    altered = replace(
        selection.response,
        model=pinned(tmp_path / "altered.json", model),
        period_table=pinned(tmp_path / "altered_periods.json", periods),
    )

    with pytest.raises(ValueError):

        load_response(replace(selection, response=altered))


def test_exact_endpoints_and_missing_bracket(tmp_path: Path) -> None:
    """
    Accepts both endpoints and refuses one-sample nonelastic coverage.
    """

    selection = selection_fixture(tmp_path)
    source = load_response(selection)
    response = interpolate_response(
        source, selection, requested((100, 1)), xr.DataArray([2], dims="degree")
    )
    expected = source.response.where(source.degree == 2, drop=True).values[::-1]
    np.testing.assert_array_equal(response.values.values[:, 0], expected)
    source = source.isel(sample=[0, 1, 2, 3, 5, 6, 7])

    with pytest.raises(ValueError, match="bracketing"):

        interpolate_response(source, selection, requested(), xr.DataArray([2], dims="degree"))


@pytest.mark.parametrize("width", [1, 2, 7])
@pytest.mark.parametrize("elastic", [False, True])
def test_compact_response_partitions(tmp_path: Path, width: int, elastic: bool) -> None:
    """
    Retains ragged coverage, complex phase and untiled elastic references across partitions.
    """

    selection = selection_fixture(tmp_path, elastic_response=elastic)
    source = load_response(selection, compact=True)
    original = source.copy(deep=True)
    frequencies = requested((20, 15, 10))
    degrees = xr.DataArray([1, 2, 3, 4], dims="degree")
    expected = interpolate_response(source, selection, frequencies, degrees)
    batches = list(response_batches(source, selection, frequencies, degrees, width))
    actual = xr.concat([batch.values for batch in batches], dim="frequency")
    assert actual.dtype == np.complex64
    np.testing.assert_allclose(actual, expected.values, rtol=3e-7)
    xr.testing.assert_identical(source, original)

    for batch in batches:

        assert batch.values.sizes["frequency"] <= width
        assert batch.elastic_values.dims == ("degree", "boundary", "component")
        assert batch.elastic_values.dtype == np.complex64
        assert batch.coverage.sample_frequency_hz.shape[0] <= width
        assert reestimation_ratio(batch).dtype == np.complex64


def test_compact_response_guards(tmp_path: Path) -> None:
    """
    Rejects DC, uncovered ragged neighbours and single-precision singular denominators.
    """

    selection = selection_fixture(tmp_path)
    source = load_response(selection)
    degrees = xr.DataArray([2, 3], dims="degree")

    for frequencies in (requested((1000, 500)), requested((2, 1)), requested() * 0):

        with pytest.raises(ValueError):

            list(response_batches(source, selection, frequencies, degrees, 1))

    batch = next(response_batches(source, selection, requested(), degrees, 1))
    batch.values.loc[{"boundary": "load", "component": "k"}] = -1 + 1e-7j

    with pytest.raises(ValueError, match="singular"):

        reestimation_ratio(batch)
