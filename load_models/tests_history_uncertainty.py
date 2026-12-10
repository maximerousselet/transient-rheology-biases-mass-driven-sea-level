"""
Checks approved pointwise ensemble histories, uncertainty methods and scientific identities.
"""

from dataclasses import replace
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import xarray as xr
from tests_studies import identity_kernel, preparation_recipe

from load_models import jobs, studies
from load_models.contracts import HistoryMethod, HistoryPolicy
from load_models.history_uncertainty import ensemble_history_bounds
from load_models.inputs import (
    bundled_ensemble,
    bundled_sources,
    load_inputs,
    read_history,
    verify_source,
)
from load_models.product_codec import decode, disk_writer, encode, verified_disk_reader
from load_models.study_recipe import expand_hypotheses, read_recipe


def synthetic_ensemble() -> xr.Dataset:
    """
    Supplies ordered members with nonuniform weights and rare extremes outside the 90% band.
    """

    years = np.arange(1900, 2019)
    values = np.array([-100, 1, 2, 4, 5, 100])[:, None] * (years[None, :] - 1899)
    return xr.Dataset(
        {"Barystatic": (("likelihood", "time"), values, {"units": "mm"})},
        coords={"likelihood": [0.001, 0.08, 0.4, 0.4, 0.118, 0.001], "time": years},
    )


def test_approved_90_percent_history() -> None:
    """
    Reproduces every plotted value in the user-validated Figure 1b review from pinned input bytes.
    """

    source = bundled_ensemble()
    verify_source(source)
    expected = np.loadtxt(
        Path(__file__).parent / "fixtures/frederikse_history_90_review.csv",
        delimiter=",",
        skiprows=1,
    )

    with xr.open_dataset(source.path) as dataset:

        actual = ensemble_history_bounds(dataset)

    np.testing.assert_array_equal(actual.year, expected[:, 0])
    np.testing.assert_allclose(
        actual.history_mm.sel(case="mean"), expected[:, 1], atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        actual.history_mm.sel(case="lower"), expected[:, 2], atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        actual.history_mm.sel(case="upper"), expected[:, 3], atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(actual.sigma_mm, expected[:, 4], atol=1e-9, rtol=0)
    assert abs(float(actual.history_mm.sel(case="mean", year=slice(2002, 2018)).mean())) < 1e-12


@pytest.mark.parametrize("method", ["percentile", "sigma", "minmax"])
def test_weighted_pointwise_methods(method: HistoryMethod) -> None:
    """
    Checks source weighting and common-datum behavior against independently known member slopes.
    """

    source = synthetic_ensemble()
    actual = ensemble_history_bounds(source, method)
    weights = source.likelihood.values
    slopes = np.array([-100, 1, 2, 4, 5, 100])
    mean_slope = weights @ slopes
    sigma_slope = np.sqrt(weights @ (slopes - mean_slope) ** 2)
    offset = mean_slope * 111
    elapsed = source.time.values - 1899
    expected = {
        "percentile": (1, 5),
        "sigma": (mean_slope - sigma_slope, mean_slope + sigma_slope),
        "minmax": (-100, 100),
    }[method]
    np.testing.assert_allclose(actual.history_mm.sel(case="mean"), mean_slope * elapsed - offset)
    np.testing.assert_allclose(actual.history_mm.sel(case="lower"), expected[0] * elapsed - offset)
    np.testing.assert_allclose(actual.history_mm.sel(case="upper"), expected[1] * elapsed - offset)
    np.testing.assert_allclose(actual.sigma_mm, sigma_slope * elapsed)


@pytest.mark.parametrize("invalid", ["weights", "negative", "nan", "units", "years", "method"])
def test_invalid_ensemble(invalid: str) -> None:
    """
    Rejects malformed scientific inputs and unsupported methods before history preparation.
    """

    source = synthetic_ensemble()

    if invalid == "weights":

        source = source.assign_coords(likelihood=np.zeros(6))

    elif invalid == "negative":

        source = source.assign_coords(likelihood=[-1, 1, 1, 1, 1, 1])

    elif invalid == "nan":

        source.Barystatic.values = source.Barystatic.values.astype(float)
        source.Barystatic.values[0, 0] = np.nan

    elif invalid == "units":

        source.Barystatic.attrs["units"] = "cm"

    elif invalid == "years":

        source = source.isel(time=slice(1, None))

    with pytest.raises(ValueError):

        ensemble_history_bounds(source, "conservative" if invalid == "method" else "percentile")


@pytest.mark.parametrize("method", get_args(HistoryMethod))
def test_history_loading_and_identity(method: HistoryMethod) -> None:
    """
    Preserves the selected path baseline and records the uncertainty method in scientific identity.
    """

    source = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    recipe = read_recipe(Path(__file__).parent / "examples/coarse_study.json")
    selected = replace(recipe, history_method=method)
    ids = [row.task_id for row in expand_hypotheses(selected, (("target", "elastic"),))]
    assert ids
    assert selected.history_method == method

    for case in ("lower", "mean", "upper"):

        result = read_history(source, HistoryPolicy(case, None, None, 0, method))
        assert result.history_mm.values[0] == 0
        assert result.attrs["history_method"] == method
        assert result.history_mm.attrs["case"] == case
        assert np.isfinite(result.history_mm).all()

    assert (
        len(
            {
                expand_hypotheses(replace(recipe, history_method=choice), (("target", "elastic"),))[
                    0
                ].task_id
                for choice in get_args(HistoryMethod)
            }
        )
        == 4
    )


def test_legacy_policy_is_not_reinterpreted(tmp_path: Path) -> None:
    """
    Reads old metadata as unspecified and rejects execution rather than inventing a new definition.
    """

    policy = HistoryPolicy("mean", None, None, 0)
    encoded = encode(policy, disk_writer(tmp_path / "arrays"))
    assert isinstance(encoded, dict)
    fields = encoded["fields"]
    assert isinstance(fields, dict)
    records = fields["items"]
    assert isinstance(records, list)
    fields["items"] = [
        record for record in records if isinstance(record, list) and record[0] != "history_method"
    ]
    restored = decode(encoded, verified_disk_reader(tmp_path / "arrays", {}))
    assert isinstance(restored, HistoryPolicy)
    assert restored.history_method is None

    with pytest.raises(ValueError, match="legacy"):

        read_history(bundled_sources()[0], restored)


def test_conservative_crossed_envelopes() -> None:
    """
    Checks crossed CSV bounds independently of the joint-ensemble statistical implementation.
    """

    source = bundled_sources()[0]
    slopes = []

    for case in ("lower", "mean", "upper"):

        history = read_history(source, HistoryPolicy(case, None, None, 0, "conservative"))
        years = history.year.values
        historical = years < 2003
        slopes.append(np.polyfit(years[historical], history.history_mm.values[historical], 1)[0])

    np.testing.assert_allclose(
        slopes, [1.2894302623, 0.99434278595, 0.69647296535], atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("method", get_args(HistoryMethod))
def test_prepared_history_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: HistoryMethod
) -> None:
    """
    Carries each selected method and its required ensemble pin into real prepared worker manifests.
    """

    recipe = replace(preparation_recipe(tmp_path), history_method=method)
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    study = studies.prepare_study(recipe, tmp_path / "study")

    for manifest in study.manifests:

        (spec,) = jobs.read_manifest(manifest)
        assert spec.settings.history.history_method == method
        roles = {item.role for item in spec.inputs.sources}
        assert ("frederikse_ensemble" in roles) == (method != "conservative")

        if method != "conservative":

            unpinned = replace(
                spec,
                inputs=replace(
                    spec.inputs,
                    sources=tuple(
                        source
                        for source in spec.inputs.sources
                        if source.role != "frederikse_ensemble"
                    ),
                ),
            )

            with pytest.raises(ValueError, match="pinned frederikse_ensemble"):

                load_inputs(unpinned)
