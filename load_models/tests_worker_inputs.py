"""
Exercises certified numerical input failures and shared/partial preparation without reconstruction.
"""

import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from tests_studies import identity_kernel, preparation_recipe

from load_models import (
    consumption,
    inputs,
    jobs,
    leakage,
    ocean,
    studies,
    study_execution,
    study_preparation,
    worker_inputs,
)
from load_models.contracts import InputProvenance, RunSpec
from load_models.products import write_verified_result
from load_models.study_records import mapping, read_json


@pytest.fixture(name="certified_case")
def build_certified_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[RunSpec, InputProvenance]:
    """
    Provides a prepared certified trend task with resident-capable scientific inputs.
    """

    return prepare_certified_case(tmp_path, monkeypatch)


def prepare_certified_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode_index: int = 0
) -> tuple[RunSpec, InputProvenance]:
    """
    Certifies real small histories/responses while replacing only optional binary DDK provisioning.
    """

    recipe = preparation_recipe(tmp_path)
    recipe = replace(recipe, product_modes=(recipe.product_modes[mode_index],))
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)

    def selected_kernel(source: object, level: int, unused_limit: int) -> xr.Dataset:
        """
        Preserves the fixture's labelled degree-eight identity observation operator.
        """

        return identity_kernel(source, level)

    monkeypatch.setattr(worker_inputs, "load_ddk_kernel", selected_kernel)
    study = studies.prepare_study(recipe, tmp_path / "study")
    spec = study_execution.task_spec(study.root, study.task_ids[0])
    certificate = worker_inputs.prepare_worker_inputs(spec, tmp_path / "certified")
    return spec, certificate


def test_certificate_rejects_damage_duplicate_keys_and_substituted_spec(
    certified_case: tuple[RunSpec, InputProvenance],
) -> None:
    """
    Rejects altered pinned bytes, ambiguous JSON and a certificate from another task.
    """

    spec, certificate = certified_case
    original = certificate.path.read_bytes()
    certificate.path.write_bytes(b"!" + original[1:])

    with pytest.raises(ValueError, match="SHA256"):

        worker_inputs.load_verified_inputs(spec, certificate)

    certificate.path.write_bytes(original)

    with pytest.raises(ValueError, match="different specification"):

        worker_inputs.load_verified_inputs(replace(spec, task_id="another-task"), certificate)

    duplicate = original.rstrip()[:-1] + b',"spec_sha256":"ambiguous"}'
    certificate.path.write_bytes(duplicate)

    with pytest.raises(ValueError, match="Duplicate JSON key"):

        worker_inputs.load_verified_inputs(spec, worker_inputs.certificate_source(certificate.path))


def test_certificate_rejects_missing_or_substituted_numerical_dependency(
    certified_case: tuple[RunSpec, InputProvenance], tmp_path: Path
) -> None:
    """
    Requires every numerical role and its exact original-source association.
    """

    spec, certificate = certified_case
    record = mapping(read_json(certificate.path))
    selected = mapping(record["numerical_sources"])
    contemporary = selected.pop("contemporary")
    certificate.path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="missing or unrelated"):

        worker_inputs.load_verified_inputs(spec, worker_inputs.certificate_source(certificate.path))

    substitute = mapping(contemporary)
    substitute["path"] = str(tmp_path / "another-observation.nc")
    selected["contemporary"] = substitute
    certificate.path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="substituted a numerical source"):

        worker_inputs.load_verified_inputs(spec, worker_inputs.certificate_source(certificate.path))


def test_consumed_dependency_must_exist_and_match_exact_bytes(
    certified_case: tuple[RunSpec, InputProvenance],
) -> None:
    """
    Rejects absent required arrays and same-size byte changes before NetCDF decoding.
    """

    spec, certificate = certified_case
    source = next(item for item in spec.inputs.sources if item.role == "contemporary")
    retained = source.path.with_suffix(".retained")
    source.path.rename(retained)

    try:

        with pytest.raises(FileNotFoundError):

            worker_inputs.load_verified_inputs(spec, certificate)

    finally:

        retained.rename(source.path)

    original = source.path.read_bytes()
    source.path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    with pytest.raises(ValueError, match="SHA256"):

        worker_inputs.load_verified_inputs(spec, certificate)


def test_consumption_rejects_same_size_mutation_after_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Detects an inode mutation even when the bytes already consumed still match the pinned digest.
    """

    path = tmp_path / "input.bin"
    path.write_bytes(b"original")
    source = worker_inputs.certificate_source(path)
    source = replace(source, role="synthetic")
    original_fstat = os.fstat
    calls = 0

    def mutate_before_second_stat(descriptor: int) -> os.stat_result:
        """
        Changes the same inode between the completed read and final consumption check.
        """

        nonlocal calls
        calls += 1

        if calls == 2:

            path.write_bytes(b"modified")

        return original_fstat(descriptor)

    monkeypatch.setattr(consumption.os, "fstat", mutate_before_second_stat)

    with pytest.raises(ValueError, match="changed during consumption"):

        consumption.read_verified_bytes(source)


def test_certified_worker_rejects_observations_with_wrong_units(
    certified_case: tuple[RunSpec, InputProvenance], tmp_path: Path
) -> None:
    """
    Preserves the legacy mm requirement even when the changed observation bytes are certified.
    """

    spec, unused_certificate = certified_case
    original = next(source for source in spec.inputs.sources if source.role == "contemporary")
    observations = consumption.read_verified_dataset(original)
    observations.ewh.attrs["units"] = "m"
    path = tmp_path / "wrong-units.nc"
    observations.to_netcdf(path)
    replacement = replace(worker_inputs.certificate_source(path), role="contemporary")
    selected = replace(
        spec,
        inputs=replace(
            spec.inputs,
            sources=tuple(
                replacement if source.role == "contemporary" else source
                for source in spec.inputs.sources
            ),
        ),
    )
    certificate = worker_inputs.prepare_worker_inputs(
        selected, tmp_path / "wrong-units", shared_root=tmp_path / "certified"
    )

    with pytest.raises(ValueError, match="must declare mm"):

        worker_inputs.load_verified_inputs(selected, certificate)


def test_consumption_rejects_symlink_and_reads_netcdf_from_verified_memory(tmp_path: Path) -> None:
    """
    Refuses indirect input files and materializes selected variables before closing memory stores.
    """

    path = tmp_path / "input.nc"
    xr.Dataset({"selected": ("x", [1.0, 2.0]), "unrelated": ("x", [3.0, 4.0])}).to_netcdf(path)
    source = replace(worker_inputs.certificate_source(path), role="synthetic")
    decoded = consumption.read_verified_dataset(source, ("selected",))
    assert tuple(decoded.data_vars) == ("selected",)
    assert decoded.selected.values.tolist() == [1.0, 2.0]
    linked = tmp_path / "linked.nc"
    linked.symlink_to(path)

    with pytest.raises(OSError):

        consumption.read_verified_bytes(replace(source, path=linked))


def test_numerical_phase_uses_only_resident_certified_inputs(
    certified_case: tuple[RunSpec, InputProvenance],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Computes after all file readers and coastal-geometry fallbacks have been disabled.
    """

    spec, certificate = certified_case
    verified = worker_inputs.load_verified_inputs(spec, certificate)
    unavailable = Mock(side_effect=AssertionError("Numerical phase reopened a scientific input."))
    monkeypatch.setattr(consumption, "read_verified_bytes", unavailable)
    monkeypatch.setattr(xr, "open_dataset", unavailable)
    monkeypatch.setattr(inputs, "verify_source", unavailable)
    monkeypatch.setattr(ocean, "verify_source", unavailable)
    monkeypatch.setattr(ocean, "coastal_ocean", unavailable)
    result = jobs.execute_verified_pipeline(verified)
    assert result.spec.scientific == spec
    receipt = write_verified_result(result, tmp_path / "published", verified)
    assert receipt.path.is_dir()
    unavailable.assert_not_called()


def test_shared_preparation_reuses_adaptation_and_rejects_changed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Shares one adapter across history studies, preserving fresh verification on reuse.
    """

    recipe = preparation_recipe(tmp_path)
    original = study_preparation.adapt_observations
    adaptations = Mock(wraps=original)
    monkeypatch.setattr(study_preparation, "adapt_observations", adaptations)

    with studies.preparation_session(tmp_path / "shared") as resources:

        first = studies.prepare_products(recipe, tmp_path / "first", resources=resources)
        second = studies.prepare_products(
            replace(recipe, frederikse=("lower",)), tmp_path / "second", resources=resources
        )
        assert first == second
        assert adaptations.call_count == 1
        reference = next(iter(second.values()))[0]
        prepared_path = Path(reference.path)
        payload = prepared_path.read_bytes()
        prepared_path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))

        with pytest.raises(ValueError, match="SHA256"):

            studies.prepare_products(recipe, tmp_path / "third", resources=resources)

    assert not resources.products.prepared
    assert not resources.collections


def test_preparation_session_certifies_a_shared_collection_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reuses producer certification across history cases without retaining numerical histories.
    """

    recipe = preparation_recipe(tmp_path)
    certify = Mock(wraps=studies.read_collection)
    monkeypatch.setattr(studies, "read_collection", certify)

    with studies.preparation_session(tmp_path / "shared") as resources:

        first = studies.certified(recipe, resources)
        second = studies.certified(replace(recipe, frederikse=("lower",)), resources)
        assert first is second
        assert certify.call_count == 1

    assert not resources.collections


def test_certified_consumption_reads_each_numerical_source_once(
    certified_case: tuple[RunSpec, InputProvenance], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Counts consumed history, pole, observation, mask and selected-kernel bytes independently.
    """

    spec, certificate = certified_case
    original = consumption.read_verified_bytes
    observed = Mock(wraps=original)
    monkeypatch.setattr(consumption, "read_verified_bytes", observed)
    monkeypatch.setattr(worker_inputs, "read_verified_bytes", observed)
    worker_inputs.load_verified_inputs(spec, certificate)
    paths = [call.args[0].path for call in observed.call_args_list]
    assert len(paths) == len(set(paths)) == 6
    assert certificate.path in paths


def test_selected_ddk_preserves_asymmetric_orientation(
    certified_case: tuple[RunSpec, InputProvenance], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Keeps the full public-reader operator's selected degrees, including its non-symmetric blocks.
    """

    spec, unused_certificate = certified_case
    source = next(item for item in spec.inputs.sources if item.role == "ddk_kernel")
    blocks = np.empty((2, 13), dtype=object)

    for cs in range(2):

        for order in range(13):

            count = 13 - max(2, order)
            blocks[cs, order] = np.arange(count * count).reshape(count, count) + 10 * cs

    monkeypatch.setattr(leakage, "checked_public_ddk_reader", Mock(return_value=blocks))
    full = leakage.load_ddk_kernel(source, 7)
    selected = leakage.load_ddk_kernel(source, 7, 8)
    xr.testing.assert_identical(
        selected, full.isel(order=slice(9), output_degree=slice(9), input_degree=slice(9))
    )
    np.testing.assert_array_equal(selected.matrix.values[0, 0, 2:, 2:], blocks[0, 0].T[:7, :7])


def test_partial_preparation_resume_reconstructs_no_existing_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Recreates only the absent task record while verifying existing prepared dependencies.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    root = tmp_path / "study"
    study = studies.prepare_study(recipe, root)
    retained = {path: path.read_bytes() for path in (root / "tasks").glob("*.json")}
    missing = root / "tasks" / f"{study.task_ids[-1]}.json"
    missing.unlink()
    unavailable = Mock(side_effect=AssertionError("Reconstructed an existing observation adapter."))
    monkeypatch.setattr(study_preparation, "adapt_observations", unavailable)
    monkeypatch.setattr(studies, "load_inputs", unavailable)
    monkeypatch.setattr(studies, "load_ddk_kernel", unavailable)
    resumed = studies.prepare_study(recipe, root)
    assert resumed == study
    assert all(path.read_bytes() == value for path, value in retained.items())
    unavailable.assert_not_called()


def test_shared_numerical_preparation_reuses_ddk_and_buffered_mask(
    certified_case: tuple[RunSpec, InputProvenance], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Shares one selected-degree kernel across task certificates without reconstructing EWH arrays.
    """

    spec, certificate = certified_case
    first = worker_inputs.certificate_dependencies(mapping(read_json(certificate.path)))
    unavailable = Mock(side_effect=AssertionError("Rebuilt a shared numerical dependency."))
    monkeypatch.setattr(worker_inputs, "load_ddk_kernel", unavailable)
    monkeypatch.setattr(xr.Dataset, "load", unavailable)
    different_task = replace(spec, task_id="other-history-task")
    second_certificate = worker_inputs.prepare_worker_inputs(
        different_task, tmp_path / "another-certificate", shared_root=tmp_path / "certified"
    )
    second = worker_inputs.certificate_dependencies(mapping(read_json(second_certificate.path)))
    assert first["prepared_ddk"] == second["prepared_ddk"]
    assert first["spatial_masks"] == second["spatial_masks"]
    assert first["spatial_masks"] == next(
        source for source in spec.inputs.sources if source.role == "spatial_masks"
    )
    unavailable.assert_not_called()


def test_certified_histories_match_each_legacy_method_without_unused_csv_reads(
    certified_case: tuple[RunSpec, InputProvenance], tmp_path: Path
) -> None:
    """
    Preserves all four history methods while statistical workers omit the CSV evidence bytes.
    """

    spec, unused_certificate = certified_case
    original = next(source for source in spec.inputs.sources if source.role == "frederikse_csv")
    ensemble = next(
        source for source in spec.inputs.sources if source.role == "frederikse_ensemble"
    )
    copied_csv = tmp_path / "history.csv"
    csv_bytes = original.path.read_bytes()

    for method in ("conservative", "percentile", "sigma", "minmax"):

        copied_csv.write_bytes(csv_bytes)
        copied_source = replace(original, path=copied_csv)
        selected = replace(
            spec,
            inputs=replace(
                spec.inputs,
                sources=tuple(
                    copied_source if source.role == "frederikse_csv" else source
                    for source in spec.inputs.sources
                ),
            ),
            settings=replace(
                spec.settings, history=replace(spec.settings.history, history_method=method)
            ),
        )
        certificate = worker_inputs.prepare_worker_inputs(
            selected, tmp_path / "histories", shared_root=tmp_path / "certified"
        )
        expected = inputs.read_history(copied_source, selected.settings.history, ensemble)

        if method != "conservative":

            copied_csv.unlink()

        verified = worker_inputs.load_verified_inputs(selected, certificate)
        xr.testing.assert_identical(verified.inputs.history_mm, expected.history_mm)


def test_legacy_response_sources_prepare_the_same_verified_numerical_response(
    certified_case: tuple[RunSpec, InputProvenance], tmp_path: Path
) -> None:
    """
    Preserves the direct model/table path while preparing a worker-owned immutable response.
    """

    spec, certificate = certified_case
    expected = worker_inputs.load_verified_inputs(spec, certificate).response
    legacy = replace(
        spec,
        inputs=replace(
            spec.inputs,
            sources=tuple(
                source for source in spec.inputs.sources if source.role != "prepared_response"
            ),
        ),
    )
    legacy_certificate = worker_inputs.prepare_worker_inputs(
        legacy, tmp_path / "legacy", shared_root=tmp_path / "certified"
    )
    verified = worker_inputs.load_verified_inputs(legacy, legacy_certificate)
    np.testing.assert_array_equal(verified.response.values, expected.values)
    np.testing.assert_array_equal(verified.response.elastic, expected.elastic)
