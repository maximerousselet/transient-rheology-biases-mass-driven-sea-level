"""
Verifies approved pole continuation, conventional spatial signs and separated harmonic projection.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_studies import preparation_recipe

from load_models import jobs, studies
from load_models.compact import geometry_from_axis, sampling_from_axis
from load_models.contracts import HarmonicConvention, InputProvenance, TimePolicy
from load_models.elastic_preparation import prepare_elastic_selection
from load_models.harmonics import (
    analyse_grid,
    cell_areas,
    fit_harmonics,
    harmonic_basis,
    synthesise_grid,
)
from load_models.history_time import build_time_axis
from load_models.pole_preparation import conventional_pole_tide, extend_c01
from load_models.spectral import sample_block
from load_models.study_records import FileRef, atomic_json, decode, mapping, read_json
from load_models.verification import file_digest, verification_scope


def test_anchored_pole_continuation() -> None:
    """
    Recovers independent analytic x/y slopes without moving observed values or inventing errors.
    """

    years = np.arange(1900, 2021, dtype=float)
    pole = xr.Dataset(
        {
            "pole_x_arcsec": ("pole_epoch", 0.002 * years, {"units": "arcsec"}),
            "pole_y_arcsec": ("pole_epoch", -0.003 * years, {"units": "arcsec"}),
            "pole_x_error_arcsec": ("pole_epoch", np.ones(years.size) * 0.001),
        },
        coords={"pole_epoch": years},
    )
    pole.pole_x_arcsec.values[-1] += 0.01
    original = pole.copy(deep=True)
    result = extend_c01(pole)
    expected_slope = np.polyfit(years[-18:] - 2003, pole.pole_x_arcsec.values[-18:], 1)[0]
    np.testing.assert_allclose(
        result.pole_x_arcsec.values[-3:],
        pole.pole_x_arcsec.values[-1] + expected_slope * np.arange(1, 4),
    )
    np.testing.assert_allclose(result.pole_y_arcsec.values[-3:], -0.003 * np.arange(2021, 2024))
    assert np.isnan(result.pole_x_error_arcsec.values[-3:]).all()
    assert result.pole_extrapolated.sum() == 3
    xr.testing.assert_identical(pole, original)

    with pytest.raises(ValueError, match="observed coverage"):

        extend_c01(pole.sel(pole_epoch=slice(1900, 2010)))


def test_iers_conventional_spatial_quadratures() -> None:
    """
    Checks both independent forcing components against IERS chapter 6.4's rounded coefficients.
    """

    arcsec = np.pi / (180 * 3600)
    pole = xr.Dataset(
        {
            "m1": ("time", [arcsec, 0.0], {"units": "rad"}),
            "m2": ("time", [0.0, arcsec], {"units": "rad"}),
        },
        coords={"time": [0.0, 1.0]},
        attrs={"signs": "m1=x-xs; m2=-(y-ys)"},
    )
    result = conventional_pole_tide(pole, "declared IERS convention")
    # Exact ALNA k2/centrifugal constants differ slightly from rounded IERS tabular values.
    np.testing.assert_allclose(result.conventional_c21, [-1.333e-9, -1.333e-9 * 0.0115], rtol=0.02)
    np.testing.assert_allclose(result.conventional_s21, [1.333e-9 * 0.0115, -1.333e-9], rtol=0.02)
    assert result.conventional_c21.attrs["units"] == "1"
    assert "conventional_c21" not in pole


@pytest.mark.parametrize("complex_field", [False, True, None])
def test_separated_projection_against_dense_oracle(complex_field: bool | None) -> None:
    """
    Matches coefficients, weighted condition and residual for non-bandlimited real/complex data.
    """

    lat = xr.DataArray(np.arange(80, -90, -20), dims="lat")
    lon = xr.DataArray(np.arange(-170, 180, 20), dims="lon")
    areas = cell_areas(lat, lon, 6371000)
    values = np.random.default_rng(1984).normal(size=(2, 9, 18))

    if complex_field:

        values = values * (1 + 0.7j)

    elif complex_field is None:

        values = (values * 10).astype(np.int64)

    domain = "frequency" if complex_field else "time"
    field = xr.DataArray(
        values,
        dims=(domain, "lat", "lon"),
        coords={domain: [0, 1], "lat": lat, "lon": lon},
        attrs={"units": "mm"},
    )
    matrix, indices = harmonic_basis(lat, lon, 5)
    weights = np.sqrt(areas.values.ravel() / float(areas.sum()))
    packed, diagnostic = fit_harmonics(matrix, weights, field)
    result = analyse_grid(field, areas, 5, HarmonicConvention("oracle"))

    np.testing.assert_allclose(
        np.stack([result.values[:, cs, degree, order] for cs, degree, order in indices]),
        packed,
        atol=3e-15,
    )

    np.testing.assert_allclose(result.attrs["condition"], diagnostic["condition"], rtol=3e-15)
    assert result.attrs["rank"] == diagnostic["rank"]
    np.testing.assert_allclose(
        synthesise_grid(result, lat, lon, HarmonicConvention("oracle")),
        (matrix @ packed).T.reshape(2, 9, 18),
        atol=1e-13,
    )
    zero = analyse_grid(field, areas, 5, HarmonicConvention("oracle", "zero"))
    assert np.all(zero.sel(cs="C", degree=0, order=0).values == 0)


def test_elastic_association_is_immutable(tmp_path: Path) -> None:
    """
    Freezes one-year elastic sample coordinates and refuses an existing table or altered model.
    """

    model_path = tmp_path / "model.json"
    content = json.dumps(
        {
            "solid_earth_parameters": {
                "model": {
                    "component_parameters": {
                        "viscous_component": False,
                        "transient_component": False,
                    }
                }
            },
            "love_numbers": {"real": {"1": [[[0.0] * 3] * 3], "2": [[[0.0] * 3] * 3]}},
        }
    )
    model_path.write_text(content, encoding="utf-8")
    source = InputProvenance(
        model_path,
        hashlib.sha256(content.encode()).hexdigest(),
        len(content.encode()),
        "elastic",
        "synthetic producer",
        (),
    )
    table = tmp_path / "periods.json"
    selection = prepare_elastic_selection(source, table, "synthetic one-year producer")
    assert json.loads(table.read_text()) == {"1": [1.0], "2": [1.0]}
    assert selection.response.elastic

    with pytest.raises(FileExistsError):

        prepare_elastic_selection(source, table, "synthetic one-year producer")

    model_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="hash"):

        prepare_elastic_selection(source, tmp_path / "altered.json", "synthetic producer")


def test_one_degree_degree_ninety_six_roundtrip() -> None:
    """
    Resolves high-order zonal/tesseral/sectorial modes without a dense global design matrix.
    """

    source = xr.DataArray(
        np.zeros((1, 2, 97, 97)),
        dims=("time", "cs", "degree", "order"),
        coords={"time": [0.0], "cs": ["C", "S"], "degree": np.arange(97), "order": np.arange(97)},
        attrs={"units": "mm"},
    )
    source.values[0, 0, [0, 1, 96, 96], [0, 1, 0, 96]] = [1.0, 2.0, -4.0, 3.0]
    source.values[0, 1, 96, 95] = -2.0
    latitude = xr.DataArray(np.arange(89.5, -90, -1), dims="lat")
    longitude = xr.DataArray(np.arange(-179.5, 180, 1), dims="lon")
    areas = cell_areas(latitude, longitude, 6371000)
    recovered = analyse_grid(
        synthesise_grid(source, latitude, longitude, HarmonicConvention("analytic")),
        areas,
        96,
        HarmonicConvention("analytic"),
    )
    np.testing.assert_allclose(recovered, source, atol=3e-14)
    assert recovered.attrs["projection_rank"] == 9409
    assert recovered.attrs["projection_condition"] < 1.04


def test_compact_geometry_keeps_actual_dates() -> None:
    """
    Adapts legacy geometry explicitly and retains DDK gaps rather than filling missing epochs.
    """

    dates = xr.DataArray(
        np.array(
            ["2002-12-15", "2003-01-15", "2003-03-15", "2022-12-15", "2023-01-15"],
            dtype="datetime64[s]",
        ),
        dims="observation",
    )
    axis = build_time_axis(TimePolicy(2629800.0), dates)
    geometry = geometry_from_axis(axis)
    assert geometry.sample_count % 2 == 1
    np.testing.assert_array_equal(
        geometry.frequencies, np.fft.rfftfreq(geometry.sample_count, 2629800)
    )
    saved = sampling_from_axis(axis)
    np.testing.assert_array_equal(saved.dates, dates.values[1:4])
    assert len(saved.dates) == 3
    assert len(sampling_from_axis(axis, saved_only=False).dates) == 5
    values = (geometry.seconds / 31557600).astype(np.float32)[:, None]
    expected = (axis.coordinates.observation_seconds.values[1:4] / 31557600).astype(np.float32)
    np.testing.assert_allclose(sample_block(values, saved, geometry)[:, 0], expected, atol=2e-5)


def test_shared_preparation_matches_independent_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Checks that shared history validation preserves every independently constructed task spec.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", lambda *unused_args: xr.Dataset())
    geometry = Mock(wraps=studies.prepare_geometry)
    monkeypatch.setattr(studies, "prepare_geometry", geometry)
    study = studies.prepare_study(recipe, tmp_path / "shared")
    assert geometry.call_count == len(recipe.product_modes)
    collection = studies.certified(recipe)

    for hypothesis, manifest in zip(
        studies.plan_study(recipe).hypotheses, study.manifests, strict=True
    ):

        (saved,) = jobs.read_manifest(manifest)
        record = mapping(read_json(study.root / "tasks" / f"{hypothesis.task_id}.json"))
        sources = record["prepared_sources"]
        assert isinstance(sources, list) and len(sources) == 2
        products = (
            decode(FileRef, sources[0]),
            decode(FileRef, sources[1]),
            saved.inputs.pole_correction_provenance,
            saved.inputs.ocean_pole_correction_provenance,
        )
        independent = studies.build_spec(recipe, hypothesis, collection, study.root, products)
        assert (
            studies.prepare_task(
                recipe,
                hypothesis,
                study.root,
                independent,
                products,
                studies.ResponsePreparation(study.root / "prepared_responses"),
            )
            == manifest
        )


@pytest.mark.parametrize("damage", ["association", "response"])
def test_prepared_inventory_reopens_without_numerical_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """
    Reopens valid manifests without preparing products and rejects altered scientific associations.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", lambda *unused_args: xr.Dataset())
    study = studies.prepare_study(recipe, tmp_path / "resume")
    monkeypatch.setattr(
        studies, "prepare_product", Mock(side_effect=AssertionError("Rebuilt inputs"))
    )
    assert studies.prepare_study(recipe, study.root) == study
    record_path = study.root / "tasks" / f"{study.task_ids[0]}.json"
    record = mapping(read_json(record_path))

    if damage == "association":

        record["target_id"] = "altered"
        atomic_json(record_path, record, replace=True)

    else:

        spec = studies.task_spec(study.root, study.task_ids[0])
        source = next(item for item in spec.inputs.sources if item.role == "prepared_response")
        array = next((source.path.parent / "arrays").glob("*.npy"))
        content = array.read_bytes()
        array.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))

    with pytest.raises(ValueError, match="pinned hypothesis|checksum mismatch"):

        studies.prepare_study(recipe, study.root)


def test_partial_preparation_only_repairs_missing_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Recovers interrupted inventory publication while preserving existing task bytes.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", lambda *unused_args: xr.Dataset())
    study = studies.prepare_study(recipe, tmp_path / "partial")
    original = {path: path.read_bytes() for path in (study.root / "tasks").glob("*.json")}
    (study.root / "tasks" / f"{study.task_ids[-1]}.json").unlink()
    prepare = Mock(wraps=studies.prepare_task)
    monkeypatch.setattr(studies, "prepare_task", prepare)
    assert studies.prepare_study(recipe, study.root) == study
    assert prepare.call_count == 1
    assert all(path.read_bytes() == value for path, value in original.items())


def test_preparation_hash_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reuses verified bytes only in scope and detects same-size edits and atomic replacements.
    """

    source = tmp_path / "source"
    source.write_bytes(b"original")
    hasher = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", hasher)

    with verification_scope():

        original = file_digest(source)
        assert file_digest(source) == original
        assert hasher.call_count == 1
        source.write_bytes(b"modified")
        changed = file_digest(source)
        assert changed != original
        assert hasher.call_count == 2
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"original")
        replacement.replace(source)
        assert file_digest(source) == original
        assert hasher.call_count == 3

    assert file_digest(source) == original
    assert hasher.call_count == 4

    with pytest.raises(RuntimeError), verification_scope():

        assert file_digest(source) == original
        raise RuntimeError("Interrupted preparation.")

    assert file_digest(source) == original
    assert hasher.call_count == 6
