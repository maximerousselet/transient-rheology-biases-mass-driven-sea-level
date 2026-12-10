"""
Checks streamed load publication and explicit numerical input certification.
"""

import io
import shutil
from collections.abc import Buffer
from dataclasses import replace
from pathlib import Path
from typing import IO

import numpy as np
import pytest
import xarray as xr
from tests_studies import identity_kernel, local_request
from tests_worker_inputs import prepare_certified_case

from load_models import certified_execution, jobs, products, study_execution, worker_inputs
from load_models.byte_streams import DigestWriter
from load_models.comparison import saved_product
from load_models.contracts import CompactRunResult, OceanMeanTrendResult
from load_models.execution_spec import encode_spec
from load_models.figure_products import buffered_ocean, ocean_mean_series
from load_models.manuscript_products import completed_product, scalar_stage_trends
from load_models.product_codec import array_digest, encode
from load_models.products import (
    payload_digest,
    read_verified_result,
    verify_spec,
    write_verified_result,
)
from load_models.study_records import atomic_json, json_value, mapping, read_json
from load_models.study_reuse import read_export


class ShortWriter(io.BytesIO):
    """
    Simulates a serializer destination accepting only part of each byte chunk.
    """

    def write(self, data: Buffer, /) -> int:
        """
        Retains partial bytes and reports their actual count.
        """

        return super().write(memoryview(data)[:-1])


def test_serialization_rejects_short_writes() -> None:
    """
    Refuses a truncated NumPy write before recording any accepted checksum bytes.
    """

    stream = ShortWriter()
    writer = DigestWriter(stream)

    with pytest.raises(OSError, match="Incomplete serialized payload write"):

        np.save(writer, np.arange(4), allow_pickle=False)

    assert stream.getvalue()
    assert writer.byte_count == 0


def test_streamed_payload_reads_each_array_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Hashes serialization bytes without rereads and consumes duplicate references only once.
    """

    values = np.arange(131072, dtype=np.float64).reshape(512, 256)[:, ::2]
    opened: list[Path] = []
    original_open = Path.open

    def observed_open(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        """
        Observes the sidecar access budget without altering file behavior.
        """

        if mode == "rb" and path.suffix == ".npy":

            opened.append(path)

        return original_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", observed_open)
    receipt = products.write_payload((values, values.copy()), tmp_path)
    assert not opened
    restored = products.read_payload(tmp_path)
    assert isinstance(restored, tuple)
    assert len(opened) == 1
    assert len(receipt.inventory) == 2
    np.testing.assert_array_equal(restored[0], values)
    np.testing.assert_array_equal(restored[1], values)

    sidecar = opened[0]
    sidecar.write_bytes(sidecar.read_bytes()[:-1])

    with pytest.raises(ValueError):

        products.read_payload(tmp_path)


@pytest.mark.parametrize("mode_index", [0, 1])
def test_certified_worker_matches_legacy_and_requires_only_numerical_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode_index: int
) -> None:
    """
    Preserves numerical results while omitting provenance-only originals in certified execution.
    """

    monkeypatch.setattr(jobs, "load_ddk_kernel", identity_kernel)
    spec, certificate = prepare_certified_case(tmp_path, monkeypatch, mode_index)
    legacy = jobs.execute_pipeline(spec)
    original = next(
        source.path for source in spec.inputs.sources if source.role == "original_observations"
    )
    retained = original.with_suffix(original.suffix + ".retained")
    original.rename(retained)

    try:

        verified = worker_inputs.load_verified_inputs(spec, certificate)
        result = jobs.execute_verified_pipeline(verified)
        assert isinstance(result, CompactRunResult)
        assert isinstance(result.payload.masks.ocean_buffered.attrs["coastal_buffer_km"], int)
        assert isinstance(legacy.payload.masks.ocean_buffered.attrs["coastal_buffer_km"], int)
        assert payload_digest(result) == payload_digest(legacy)
        receipt = write_verified_result(result, tmp_path / "results", verified)
        assert payload_digest(read_verified_result(receipt.path, verified)) == payload_digest(
            result
        )

        with pytest.raises(FileNotFoundError):

            verify_spec(spec)

    finally:

        retained.rename(original)


@pytest.mark.parametrize("interrupted", [False, True])
def test_failed_certified_publication_has_no_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    """
    Retains terminal attempt evidence without accepting rename failure or interrupted publication.
    """

    spec, certificate = prepare_certified_case(tmp_path, monkeypatch)
    verified = worker_inputs.load_verified_inputs(spec, certificate)
    root = tmp_path / "attempts-root"
    attempt = root / "attempts" / spec.task_id / "failed-publication"
    attempt.mkdir(parents=True)

    def failed_publish(unused_temporary: Path, unused_destination: Path) -> None:
        """
        Fails after serialization, before any result directory becomes visible.
        """

        if interrupted:

            raise SystemExit(143)

        raise OSError("Injected rename failure.")

    monkeypatch.setattr(products, "publish_directory", failed_publish)

    with pytest.raises(SystemExit if interrupted else OSError):

        certified_execution.compute_attempt(
            root,
            verified,
            replace(local_request(), measure_resources=True),
            attempt,
            {
                "save_intermediates": False,
                "ocean_mean_trends_only": False,
                "certificate": worker_inputs.provenance_record(certificate),
                "spec": json_value(encode_spec(spec)),
            },
        )

    assert not (attempt / "completion.json").exists()
    assert not (root / "completions" / f"{spec.task_id}.json").exists()
    assert not tuple((attempt / "result").rglob("complete.json"))
    terminal = mapping(read_json(attempt / "events" / "000002.json"))
    assert terminal["state"] == ("interrupted" if interrupted else "failed")
    measurements = mapping(read_json(attempt / "measurements.json"))
    assert "cpu_seconds" in measurements and "peak_rss_bytes" in measurements


def test_deep_status_reuses_hashes_only_within_one_operation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies a shared original once per strict status call and rechecks it in the next audit.
    """

    spec, _ = prepare_certified_case(tmp_path, monkeypatch)
    original = next(
        source.path for source in spec.inputs.sources if source.role == "original_observations"
    )
    opened: list[Path] = []
    original_open = Path.open

    def observed_open(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        """
        Counts actual provenance reads while retaining normal filesystem behavior.
        """

        if mode == "rb" and path == original:

            opened.append(path)

        return original_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", observed_open)
    study_execution.study_status(tmp_path / "study")
    assert opened == [original]
    study_execution.study_status(tmp_path / "study")
    assert opened == [original, original]


@pytest.fixture(params=(False, True), name="certified_archive")
def build_certified_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[Path, str, bool, str]:
    """
    Publishes a real certified attempt and moves it away from its unavailable preparation inputs.
    """

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    spec, certificate = prepare_certified_case(inputs, monkeypatch)
    verified = worker_inputs.load_verified_inputs(spec, certificate)
    scalar = request.param
    assert isinstance(scalar, bool)
    root = tmp_path / "archive"
    task_record = root / "tasks" / f"{spec.task_id}.json"
    task_record.parent.mkdir(parents=True)
    shutil.copyfile(inputs / "study" / "study.json", root / "study.json")
    shutil.copyfile(inputs / "study" / "tasks" / task_record.name, task_record)

    if scalar:

        atomic_json(
            root / "export-policy.json",
            {"schema": "load.export-policy/v1", "ocean_mean_trends_only": True},
        )

    attempt = root / "attempts" / spec.task_id / "certified-attempt"
    attempt.mkdir(parents=True)
    product = certified_execution.compute_attempt(
        root,
        verified,
        local_request(),
        attempt,
        {
            "save_intermediates": False,
            "ocean_mean_trends_only": scalar,
            "certificate": worker_inputs.provenance_record(certificate),
            "spec": json_value(encode_spec(spec)),
        },
    )
    expected = payload_digest(
        read_verified_result(product, verified, ocean_mean_trends_only=scalar)
    )
    inputs.rename(tmp_path / "unavailable-inputs")
    moved = root.rename(tmp_path / "moved-archive")
    return moved, spec.task_id, scalar, expected


def test_progress_does_not_read_scientific_payloads(
    certified_archive: tuple[Path, str, bool, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reports markers with unavailable original inputs and damaged arrays without claiming integrity.
    """

    root, task, _, _ = certified_archive
    sidecar = next((root / "attempts" / task).rglob("*.npy"))
    sidecar.write_bytes(b"damaged scientific payload")

    def forbidden(*unused_arguments: object, **unused_keywords: object) -> None:
        """
        Makes scientific verification or loading fail if operational progress invokes it.
        """

        raise AssertionError("Operational progress opened a scientific dependency.")

    monkeypatch.setattr(study_execution, "task_spec", forbidden)
    monkeypatch.setattr(study_execution, "verify_completion", forbidden)
    monkeypatch.setattr(products, "read_payload", forbidden)
    progress = study_execution.study_progress(root)
    assert "scientific content has not been verified" in str(progress["assurance"])
    rows = progress["tasks"]
    assert isinstance(rows, list)
    assert {"task_id": task, "state": "reported_completed"} in rows


def test_certified_archive_readers_without_original_inputs(
    certified_archive: tuple[Path, str, bool, str],
) -> None:
    """
    Preserves exact full/scalar payloads through figure, comparison and moved-archive readers.
    """

    root, task, scalar, expected = certified_archive
    result, _ = completed_product(root, task)
    assert payload_digest(result) == expected

    if scalar:

        assert payload_digest(read_export(root, task)[1]) == expected

    else:

        assert payload_digest(saved_product(root / "completions" / f"{task}.json")) == expected

    completion_path = root / "completions" / f"{task}.json"
    completion = mapping(read_json(completion_path))
    completion["spec"] = json_value(encode(result.spec.scientific, array_digest))
    atomic_json(completion_path, completion, replace=True)
    atomic_json(
        root / "attempts" / task / "certified-attempt" / "completion.json", completion, replace=True
    )
    assert payload_digest(completed_product(root, task)[0]) == expected


@pytest.mark.parametrize("damage", ["spec", "certificate", "policy", "payload"])
def test_certified_archive_rejects_damaged_associations(
    certified_archive: tuple[Path, str, bool, str], damage: str
) -> None:
    """
    Rejects changed scientific, certificate, export and payload evidence after moving an archive.
    """

    root, task, scalar, _ = certified_archive
    completion_path = root / "completions" / f"{task}.json"
    completion = mapping(read_json(completion_path))

    if damage == "payload":

        product = root / str(completion["result"])
        next((product / "arrays").glob("*.npy")).write_bytes(b"damaged")

    else:

        if damage == "spec":

            completion["spec"] = {}

        elif damage == "certificate":

            mapping(completion["certificate"])["sha256"] = "0" * 64

        else:

            completion["ocean_mean_trends_only"] = not scalar

        atomic_json(completion_path, completion, replace=True)
        atomic_json(
            root / "attempts" / task / "certified-attempt" / "completion.json",
            completion,
            replace=True,
        )

    with pytest.raises(ValueError):

        completed_product(root, task)

    with pytest.raises(ValueError):

        if scalar:

            read_export(root, task)

        else:

            saved_product(completion_path)


def test_certified_figure_arrays_without_original_geometry(
    certified_archive: tuple[Path, str, bool, str],
) -> None:
    """
    Derives plot arrays from saved masks and fields while retaining explicit custom-buffer inputs.
    """

    root, task, scalar, _ = certified_archive
    result, _ = completed_product(root, task)

    if scalar:

        assert isinstance(result, OceanMeanTrendResult)
        assert scalar_stage_trends(result).shape == (5,)
        return

    assert isinstance(result, CompactRunResult)
    masks = result.payload.masks
    xr.testing.assert_equal(
        buffered_ocean(result, masks.ocean, 300), masks.ocean_buffered.rename(masks.ocean.name)
    )
    restricted = masks.ocean & (masks.lat > 0)
    np.testing.assert_array_equal(
        buffered_ocean(result, restricted, 300), masks.ocean_buffered & restricted
    )
    series = ocean_mean_series(result, result.payload)
    assert set(series.data_vars) == {"load", "geoid", "obd"}
    assert all(variable.attrs["units"] == "mm" for variable in series.data_vars.values())
    assert bool(np.isfinite(series.to_array()).all())

    with pytest.raises(FileNotFoundError):

        buffered_ocean(result, masks.ocean, 100)

    with pytest.raises(FileNotFoundError):

        buffered_ocean(result, masks.ocean.isel(lat=slice(None, None, 2)), 300)
