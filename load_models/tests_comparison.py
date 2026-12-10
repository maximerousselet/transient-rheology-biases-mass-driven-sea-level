"""
Checks transferred inventories, exact scientific differences and damaged saved products.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from tests_contracts import compact_fixture

from load_models import workflow_validation as validation
from load_models.comparison import compare_pipelines, pipeline_products, saved_product
from load_models.numerical_comparison import compare_values, ocean_trends
from load_models.products import digest_file, payload_digest, write_payload
from load_models.study_recipe import read_recipe
from load_models.study_records import atomic_json, wire


def inventory(root: Path, targets: int = 2) -> None:
    """
    Builds small explicit configured studies with independent run names and task IDs.
    """

    summaries = []
    template = read_recipe(Path(__file__).parent / "examples/coarse_study.json")

    for case in ("min", "mean", "max"):

        name = f"{root.name}-{case}"
        directory = root / name
        tasks = []

        recipe = replace(
            template,
            study=name,
            target_ids=tuple(str(index) for index in range(targets)),
            products=(template.products[0],),
            product_modes=(template.product_modes[0],),
            frederikse=(case,),
            lia=(template.lia[0],),
        )
        atomic_json(root / "configuration" / f"{name}.json", wire(recipe))

        for index in range(targets):

            task = f"{root.name}-{index}"
            tasks.append(task)
            atomic_json(
                directory / f"tasks/{task}.json",
                {
                    "target_id": str(index),
                    "product": {
                        "selector": recipe.product_modes[0].product,
                        "source": {"path": str(root)},
                    },
                    "mode": "trend",
                    "lia": wire(recipe.lia[0]),
                    "frederikse_canonical": {"min": "lower", "mean": "mean", "max": "upper"}[case],
                },
            )
        atomic_json(directory / "study.json", {"requested_task_ids": tasks, "recipe": wire(recipe)})
        summaries.append({"study": name, "task_count": targets, "state": "completed"})
    atomic_json(
        root / "pipeline-completion.json",
        {
            "scope": "test",
            "load_tasks": sum(row["task_count"] for row in summaries),
            "studies": summaries,
        },
    )


@pytest.mark.parametrize("targets", [1, 3])
def test_portable_inventory(tmp_path: Path, targets: int) -> None:
    """
    Matches independent run names and rejects missing task evidence.
    """

    local, cluster = tmp_path / "local", tmp_path / "cluster"
    inventory(local, targets)
    inventory(cluster, targets)
    assert pipeline_products(local).keys() == pipeline_products(cluster).keys()
    next(cluster.glob("*/tasks/*.json")).unlink()

    with pytest.raises(FileNotFoundError):

        pipeline_products(cluster)


def test_exact_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Detects changed scientific output while allowing execution partition changes.
    """

    local, cluster = tmp_path / "local", tmp_path / "cluster"
    inventory(local)
    inventory(cluster)
    result = compact_fixture(tmp_path)
    other = replace(result, execution=replace(result.execution, harmonic_width=1))
    monkeypatch.setattr(
        "load_models.comparison.saved_product",
        lambda path: result if path.is_relative_to(local) else other,
    )
    assert not compare_pipelines(local, cluster)
    other = replace(other, normalization=replace(other.normalization, converged=False))
    assert len(compare_pipelines(local, cluster)) == len(pipeline_products(local))


def test_saved_integrity(tmp_path: Path) -> None:
    """
    Reloads without original input access and rejects tampered array bytes.
    """

    result = compact_fixture(tmp_path)
    product = tmp_path / "attempts/task/attempt/result/product"
    product.mkdir(parents=True)
    write_payload(result, product)
    atomic_json(
        product / "complete.json",
        {
            "checksums_sha256": digest_file(product / "checksums.json"),
            "spec_sha256": payload_digest(result.spec),
        },
    )
    completion = {
        "attempt_id": "attempt",
        "result": str(product.relative_to(tmp_path)),
        "scientific_identity": payload_digest(result.spec.scientific),
    }
    atomic_json(tmp_path / "attempts/task/attempt/completion.json", completion)
    path = tmp_path / "completions/task.json"
    atomic_json(path, completion)
    assert payload_digest(saved_product(path)) == payload_digest(result)
    transferred = tmp_path / "backup"
    shutil.copytree(tmp_path / "attempts", transferred / "attempts")
    shutil.copytree(tmp_path / "completions", transferred / "completions")
    assert payload_digest(saved_product(transferred / "completions/task.json")) == payload_digest(
        result
    )
    next((product / "arrays").glob("*.npy")).write_bytes(b"damaged")

    with pytest.raises(ValueError, match="checksum"):

        saved_product(path)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "unexpected", "study", "count"])
def test_configured_inventory_damage(tmp_path: Path, damage: str) -> None:
    """
    Rejects incomplete or substituted inventories even when their total size is unchanged.
    """

    inventory(tmp_path)
    directory = next(path.parent for path in tmp_path.glob("*/study.json"))
    path = directory / "study.json"
    record = json.loads(path.read_text())

    if damage == "missing":

        record["requested_task_ids"].pop()

    elif damage == "duplicate":

        record["requested_task_ids"][1] = record["requested_task_ids"][0]

    elif damage == "unexpected":

        task = directory / "tasks" / f"{record['requested_task_ids'][0]}.json"
        row = json.loads(task.read_text())
        row["target_id"] = "unrequested"
        task.write_text(json.dumps(row))

    else:

        completion_path = tmp_path / "pipeline-completion.json"
        completion = json.loads(completion_path.read_text())

        if damage == "study":

            removed = completion["studies"].pop()
            completion["load_tasks"] -= removed["task_count"]

        else:

            completion["load_tasks"] += 1

        completion_path.write_text(json.dumps(completion))

    path.write_text(json.dumps(record))

    with pytest.raises(ValueError):

        pipeline_products(tmp_path)


def test_verifier_uses_configured_harmonic_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reloads a single low-degree case and still rejects changed original observations.
    """

    result = compact_fixture(tmp_path)
    original = result.payload.observations.original.values
    history = SimpleNamespace(
        geometry=result.geometry,
        axis=SimpleNamespace(
            coordinates=SimpleNamespace(observation=result.payload.observations.date)
        ),
        observations=original.reshape(len(original), -1).copy(),
    )
    atomic_json(tmp_path / "study.json", {"requested_task_ids": ["one"]})
    atomic_json(
        tmp_path / "tasks/one.json",
        {"target_id": "one", "product": "synthetic", "lia": "off"},
    )
    monkeypatch.setattr(validation, "task_spec", lambda *args: result.spec.scientific)
    monkeypatch.setattr(validation, "verify_completion", lambda *args: tmp_path)
    monkeypatch.setattr(validation, "read_result", lambda *args: result)
    monkeypatch.setattr(validation, "load_inputs", lambda *args: (None, ()))
    monkeypatch.setattr(validation, "prepare_history", lambda *args: history)
    assert len(validation.verify_case(tmp_path, "mean")) == 1
    history.observations[0, 0] += 1

    with pytest.raises(ValueError, match="Saved observations"):

        validation.verify_case(tmp_path, "mean")


def test_inventory_uses_pinned_revision(tmp_path: Path) -> None:
    """
    Refuses missing configurations even when completion summaries are reduced to match.
    """

    inventory(tmp_path)
    paths = tuple((tmp_path / "configuration").glob("*.json"))
    atomic_json(
        tmp_path / "revision.json",
        {"configuration": {"recipes": [json.loads(path.read_text()) for path in paths]}},
    )
    assert pipeline_products(tmp_path)
    paths[0].unlink()

    with pytest.raises(ValueError, match="pinned execution revision"):

        pipeline_products(tmp_path)


def test_numerical_metrics_and_nonfinite_values() -> None:
    """
    Checks signed errors, asymmetric relative tolerances, missing data and strict coordinates.
    """

    failures, reports = compare_values(np.array([1.0, 3.0]), np.array([2.0, 4.0]), "x", 0, 0)
    assert failures and "bias=1, rms=1, max_abs=1" in reports[-1]
    assert not compare_values(np.array([1.0]), np.array([2.0]), "x", 1, 0)[0]
    assert compare_values(np.array([1.0]), np.array([2.0]), "x", 0, 0.5)[0]
    assert compare_values(np.array([np.nan]), np.array([1.0]), "x", 1, 0)[0]
    assert compare_values(np.array([np.inf]), np.array([-np.inf]), "x", 0, 0)[0]
    first = xr.DataArray([1.0], dims="x", coords={"x": [0.0]}, attrs={"units": "mm"})
    assert compare_values(first, first.assign_coords(x=[1.0]), "x", 10, 0)[0]


def test_ocean_trend_constant_harmonic(tmp_path: Path) -> None:
    """
    Recovers an analytic spatially uniform 2 mm/year signal without map synthesis.
    """

    result = compact_fixture(tmp_path)
    dates = np.array(["2003-01-01", "2004-01-01", "2005-01-01"], dtype="datetime64[ns]")
    values = np.zeros((3, 3, 3), dtype=np.float32)
    values[:, 0, 0] = [0, 2, 4]
    fields = xr.Dataset(
        {"history": (("date", "packed_row", "packed_col"), values, {"units": "mm"})},
        coords={"date": dates},
    )
    masks = result.payload.masks.assign(ocean_buffered=result.payload.masks.ocean)
    result = replace(result, payload=replace(result.payload, fields=fields, masks=masks))
    assert float(ocean_trends(result).history) == pytest.approx(2.0, abs=1e-12)
