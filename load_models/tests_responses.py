"""
Verifies once-only FFT response preparation, immutable reuse and model/grid identity boundaries.
"""

import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_love_numbers import requested, selection_fixture
from tests_pipeline import compact_case
from tests_studies import identity_kernel, preparation_recipe, synthetic_collection

from load_models import response_products, responses, studies, study_collection
from load_models.contracts import BatchPolicy
from load_models.histories import prepare_history
from load_models.jobs import workspace_python
from load_models.love_numbers import interpolate_response
from load_models.pipeline import run_compact_pipeline
from load_models.products import write_payload
from load_models.response_io import load_response
from load_models.response_products import ResponsePreparation, read_prepared_response
from load_models.responses import prepare_response
from load_models.spectral import FourierGeometry
from load_models.study_records import FileRef


def geometry(count: int = 9, step_years: float = 3) -> FourierGeometry:
    """
    Defines a small exact odd FFT grid bracketed by the synthetic Love-number source.
    """

    return FourierGeometry(
        count, step_years * 31557600, 0, "2003-01-01", (count - 1) // 2, 2, (0, 31557600.0)
    )


def test_prepared_response_matches_interpolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Matches the original numerical oracle and never interpolates when slicing prepared responses.
    """

    selection = selection_fixture(tmp_path)
    source = load_response(selection, compact=True)
    original = source.copy(deep=True)
    prepared = prepare_response(source, selection, geometry(), 4, 2)
    expected = interpolate_response(
        source,
        selection,
        xr.DataArray(geometry().frequencies[1:], dims="frequency", attrs={"units": "Hz"}),
        xr.DataArray([1, 2, 3, 4], dims="degree"),
    )
    np.testing.assert_allclose(prepared.values, expected.values, rtol=3e-7)
    np.testing.assert_array_equal(
        prepared.values, prepare_response(source, selection, geometry(), 4, 1).values
    )
    monkeypatch.setattr(
        responses, "response_batches", Mock(side_effect=AssertionError("Repeated interpolation."))
    )

    for frequency in (prepared.frequencies, prepared.frequencies[:1], prepared.frequencies[1:]):

        batch = prepared.batch(frequency)
        assert batch.values.dtype == batch.elastic_values.dtype == np.complex64
        assert np.shares_memory(batch.values.values, prepared.values)
        assert not batch.values.values.flags.writeable
        assert not batch.elastic_values.values.flags.writeable

    with pytest.raises(ValueError, match="exact contiguous"):

        prepared.batch(requested().values)

    xr.testing.assert_identical(source, original)


def test_response_input_reuse_and_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reuses one verified artifact and distinguishes changed models, FFT lengths, steps and degrees.
    """

    source_root = tmp_path / "source"
    source_root.mkdir()
    selection = selection_fixture(source_root)
    root = tmp_path / "responses"
    first = ResponsePreparation(root).prepare(selection, geometry(), 4, 2)
    reader = ResponsePreparation(root)

    with monkeypatch.context() as repeated:

        repeated.setattr(
            response_products,
            "prepare_response",
            Mock(side_effect=AssertionError("Repeated interpolation.")),
        )
        assert reader.prepare(selection, geometry(), 4, 1) == first
        assert reader.prepare(selection, geometry(), 4, 3) == first

    assert read_prepared_response(first, selection).values.dtype == np.complex64
    paths = {first.path}

    for grid, limit in ((geometry(11), 4), (geometry(step_years=4), 4), (geometry(), 3)):

        paths.add(reader.prepare(selection, grid, limit).path)

    elastic_root = tmp_path / "elastic"
    elastic_root.mkdir()
    other = selection_fixture(elastic_root, elastic_response=True)
    paths.add(reader.prepare(other, geometry(), 4).path)
    assert len(paths) == 5

    with pytest.raises(ValueError, match="does not match"):

        read_prepared_response(first, selection).validate_grid(selection, geometry(11), 4)

    array = next((first.path.parent / "arrays").glob("*.npy"))
    array.write_bytes(array.read_bytes() + b"damaged")

    with pytest.raises(ValueError, match="checksum"):

        read_prepared_response(first, selection)

    with pytest.raises(ValueError, match="checksum"):

        ResponsePreparation(root).prepare(selection, geometry(), 4)


def test_pipeline_and_exports_reuse_prepared_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reuses responses across all stages, normalization trials and optional diagnostic exports.
    """

    spec, inputs, source, kernel = compact_case(tmp_path)
    spec = replace(spec, settings=replace(spec.settings, initial_normalization=2))
    baseline = run_compact_pipeline(spec, inputs, source, kernel, BatchPolicy(4, 31, 17))
    history = prepare_history(spec, inputs)
    prepared = prepare_response(source, spec.inputs.response, history.geometry, 2, 29)
    monkeypatch.setattr(
        responses, "response_batches", Mock(side_effect=AssertionError("Repeated interpolation."))
    )
    result = run_compact_pipeline(
        spec, inputs, prepared, kernel, BatchPolicy(4, 31, 17), tmp_path / "exports"
    )
    assert len(result.normalization.steps) >= 2
    xr.testing.assert_identical(result.payload.fields, baseline.payload.fields)
    assert list((tmp_path / "exports/love_numbers").glob("*.npz"))


def test_studies_share_response_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Shares model/grid preparations across load modes, histories, LIA choices and threshold settings.
    """

    recipe = preparation_recipe(tmp_path)
    store = ResponsePreparation(tmp_path / "shared-responses")
    counter = Mock(wraps=prepare_response)
    monkeypatch.setattr(response_products, "prepare_response", counter)
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    studies.prepare_study(recipe, tmp_path / "first", store)
    count = counter.call_count
    assert count == len(store.sources) and count > 0
    changed = replace(
        recipe, study="other-threshold", spatial=replace(recipe.spatial, threshold_mm_per_year=6.0)
    )
    studies.prepare_study(changed, tmp_path / "second", store)
    assert counter.call_count == count


def test_response_preparation_across_processes(tmp_path: Path) -> None:
    """
    Publishes once when independent worker processes request the same model and Fourier grid.
    """

    selection = selection_fixture(tmp_path)
    manifest = tmp_path / "selection"
    manifest.mkdir()
    write_payload(selection, manifest)
    code = """
import sys
import time
from pathlib import Path
from load_models import response_products
from load_models.contracts import ModelSelection
from load_models.products import read_payload
from load_models.response_products import ResponsePreparation
from load_models.spectral import FourierGeometry
root = Path(sys.argv[1])
selection = read_payload(root / "selection")
assert isinstance(selection, ModelSelection)
original = response_products.prepare_response
def counted(*arguments):
    with (root / "calls").open("a") as stream:
        stream.write("1")
    time.sleep(0.2)
    return original(*arguments)
response_products.prepare_response = counted
response = ResponsePreparation(root / "shared").prepare(selection, FourierGeometry(9, 3*31557600.0, 0, "2003-01-01", 4, 2, (0, 31557600.0)), 4, 2)
print(response.sha256)
"""

    with subprocess.Popen(
        [str(workspace_python()), "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True
    ) as first:

        with subprocess.Popen(
            [str(workspace_python()), "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True
        ) as second:

            first_output, _ = first.communicate(timeout=30)
            second_output, _ = second.communicate(timeout=30)
            assert first.returncode == second.returncode == 0

    assert first_output == second_output
    assert (tmp_path / "calls").read_text() == "1"


def test_scoped_collection_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reads only selected degree-eight targets and controls while retaining their integrity checks.
    """

    path = synthetic_collection(tmp_path)
    full = studies.read_collection(path)
    target = full.targets[0]
    original = study_collection.read_entry
    visited: list[str] = []

    def tracked_entry(
        root: Path, reference: FileRef, expected_id: str, recipe_sha256: str
    ) -> study_collection.CertifiedEntry:
        """
        Records actual model verification rather than merely selected return values.
        """

        visited.append(expected_id)
        return original(root, reference, expected_id, recipe_sha256)

    monkeypatch.setattr(study_collection, "read_entry", tracked_entry)
    scoped = studies.read_collection(path, (target.task_id,), selected_only=True)
    assert set(visited) == {target.task_id, target.elastic_reference_id}
    assert len(visited) == 2
    assert scoped.selection(target.task_id) == full.selection(target.task_id)
    assert scoped.collection == full.collection
    visited.clear()
    control = full.references[0]
    assert (
        studies.read_collection(path, (control.task_id,), selected_only=True).targets
        == full.references
    )
    assert visited == [control.task_id]
    study_collection.verify_worker_selection(
        full.collection.source(tmp_path), target.task_id, full.selection(target.task_id)
    )

    with pytest.raises(ValueError, match="pinned certified collection"):

        study_collection.verify_worker_selection(
            replace(full.collection.source(tmp_path), sha256="0" * 64),
            target.task_id,
            full.selection(target.task_id),
        )

    unrelated = full.targets[1].response.model.path
    unrelated.write_text("{}")
    assert studies.read_collection(path, (target.task_id,), selected_only=True) == scoped

    with pytest.raises(ValueError):

        studies.read_collection(path)

    with pytest.raises(ValueError, match="explicit targets"):

        studies.read_collection(path, selected_only=True)

    target.response.model.path.write_text("{}")

    with pytest.raises(ValueError):

        studies.read_collection(path, (target.task_id,), selected_only=True)
