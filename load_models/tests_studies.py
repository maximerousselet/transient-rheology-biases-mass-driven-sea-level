"""
Checks certified collection consumption, explicit sweep identity and coarse preparation lifecycles.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models import jobs, studies
from load_models.contracts import EwhReference, SpatialPolicy, TimePolicy
from load_models.inputs import bundled_sources
from load_models.pole_preparation import IERS_POLE_MODEL
from load_models.response_io import REFERENCE_FRAME
from load_models.study_collection import producer_recipe_digest, read_collection
from load_models.study_preparation import (
    coverage_for_dates,
    geographic_masks,
    prepare_observations,
    selected_reference,
    verify_coverage,
)
from load_models.study_recipe import LoadStudyRecipe, expand_hypotheses
from load_models.study_records import (
    FileRef,
    atomic_json,
    decode,
    digest,
    file_ref,
    identity,
    mapping,
    owned_path,
    read_json,
    study_lock,
    wire,
)
from symbolic_base_models import execution


def fixture_wire() -> dict[str, object]:
    """
    Loads the normative synthetic design without treating illustrative hashes as real sources.
    """

    path = Path(__file__).resolve().parents[1] / "docs/examples/load_pipeline_w1.json"
    return json.loads(path.read_bytes())


def pin(path: Path, value: object) -> FileRef:
    """
    Publishes one temporary synthetic JSON file and pins its actual bytes.
    """

    atomic_json(path, value)
    return replace(file_ref(path, path.parent, "synthetic"), path=str(path))


def synthetic_collection(root: Path, degrees: tuple[int, ...] = tuple(range(1, 9))) -> Path:
    """
    Publishes a complete degree-eight two-target collection with distinct explicit elastic control.
    """

    profile = pin(root / "profiles/profile.json", {"synthetic": True})
    profile = replace(profile, path="profiles/profile.json")
    recipe = {"schema": "alna.study.recipe/v1", "study": "synthetic-collection"}
    recipe_sha = digest(recipe)
    tasks = []
    reference_id = ""

    for kind, name in (("reference", "control"), ("rheology", "first"), ("rheology", "second")):

        elastic = kind == "reference"
        periods = {
            str(degree): [1.0] if elastic else [0.002 if name == "second" else 0.001, 100000.0]
            for degree in degrees
        }
        components = {
            "viscous_component": not elastic,
            "transient_component": False,
        }
        science = {
            "kind": kind,
            "profiles": {
                key: wire(profile) for key in ("elastic", "viscous", "transient", "attenuation")
            },
            "model": {"radius_unit_m": 6371000.0},
            "components": components,
            "parameters": [],
            "integration": {"compute_tides": False, "compute_partials": False},
            "periods_years": periods,
        }

        if not elastic:

            science["elastic_reference_id"] = reference_id

        task_id = "alna-" + digest(
            identity(
                mapping(json.loads(json.dumps({"schema": "alna.study.identity/v1", **science})))
            )
        )

        if elastic:

            reference_id = task_id

        structure = {"dynamic_term": False, "i_layer_icb": 0, "i_layer_cmb": 1}
        publish_task(
            root,
            task_id,
            {
                "name": name,
                "recipe_sha256": recipe_sha,
                "elastic_reference_id": reference_id,
                **science,
            },
            periods,
            components,
            structure,
        )
        tasks.append(task_id)

    atomic_json(
        root / "study.json",
        {
            "schema": "study.record/v1",
            "recipe": recipe,
            "recipe_sha256": recipe_sha,
            "requested_task_ids": tasks,
            "scheduler_logs": [],
        },
    )
    atomic_json(
        root / "collection.json",
        {
            "schema": "alna.study.collection/v1",
            "study": "synthetic-collection",
            "recipe_sha256": recipe_sha,
            "requested_task_ids": tasks,
            "load_target_ids": tasks[1:],
            "entries": [
                wire(file_ref(root / f"completions/{task_id}.json", root, "completion"))
                for task_id in tasks
            ],
            "complete": True,
        },
    )
    return root / "collection.json"


def coarse_policy() -> SpatialPolicy:
    """
    Uses the required 20-degree degree-eight workflow grid with an explicit float32 budget.
    """

    return SpatialPolicy(
        8, tuple(np.arange(80.0, -90, -20)), tuple(np.arange(-170.0, 180, 20)), 1e-4
    )


def observations() -> xr.Dataset:
    """
    Retains December 2002 support, complete monthly output and a later outer support epoch.
    """

    dates = np.arange("2002-12", "2023-02", dtype="datetime64[M]") + np.timedelta64(14, "D")
    policy = coarse_policy()
    trend = np.arange(len(dates))[:, None, None] * np.ones((1, 9, 18))
    return xr.Dataset(
        {
            "ewh": (("time", "lat", "lon"), trend, {"units": "mm"}),
            "interpolated": ("time", (np.arange(len(dates)) % 7 == 0).astype(np.int8)),
        },
        coords={
            "time": dates,
            "lat": list(policy.quadrature_latitudes),
            "lon": list(policy.quadrature_longitudes),
        },
    )


def test_w1_inventory_and_identity() -> None:
    """
    Reproduces the exact 72-row design and retains requested/canonical scenario labels.
    """

    fixture = fixture_wire()
    recipe = decode(LoadStudyRecipe, mapping(json.loads(json.dumps(fixture["load_recipe"]))))
    collection = fixture["collection"]
    assert isinstance(collection, dict)
    targets = collection["load_target_ids"]
    assert isinstance(targets, list)
    expanded = expand_hypotheses(recipe, tuple((item, "reference") for item in targets))
    assert [
        {
            "index": index,
            "target_id": row.target_id,
            "product": row.product.selector,
            "mode": row.mode,
            "lia": row.lia.name,
            "frederikse_requested": row.frederikse_requested,
            "frederikse_canonical": row.frederikse_canonical,
        }
        for index, row in enumerate(expanded, 1)
    ] == fixture["inventory"]
    assert len(expanded) == 72
    assert len({item.task_id for item in expanded}) == 72
    relabelled = replace(
        recipe, lia=tuple(replace(row, name=f"renamed{i}") for i, row in enumerate(recipe.lia))
    )
    assert {
        row.task_id
        for row in expand_hypotheses(relabelled, tuple((item, "reference") for item in targets))
    } == {row.task_id for row in expanded}
    assert {row.frederikse_requested for row in expanded} == {"min", "mean", "max"}


@pytest.mark.parametrize("mutation", ["alias", "monthly", "lia", "extra", "bool", "nonfinite"])
def test_recipe_rejects_malformed(mutation: str, tmp_path: Path) -> None:
    """
    Rejects ambiguous axes, unsupported modes and malformed scalar/wire types.
    """

    recipe = fixture_wire()["load_recipe"]
    assert isinstance(recipe, dict)

    if mutation == "alias":

        recipe["frederikse"] = ["min", "lower"]

    elif mutation == "monthly":

        recipe["product_modes"] = [{"product": "csr_ddk5", "mode": "monthly"}]

    elif mutation == "lia":

        recipe["lia"] = [
            {"name": "on", "enabled": True, "start_year": None, "end_year": None, "amplitude_mm": 1}
        ]

    elif mutation == "extra":

        recipe["unexpected"] = True

    elif mutation == "bool":

        recipe["initial_normalization"] = True

    else:

        recipe["initial_normalization"] = float("nan")

    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")

    with pytest.raises(ValueError):

        studies.read_recipe(path)


def test_certified_collection_and_coverage(tmp_path: Path) -> None:
    """
    Verifies complete arrays and reference links before checking full-history frequency support.
    """

    path = synthetic_collection(tmp_path)
    collection = read_collection(path)
    assert len(collection.entries) == 3 and len(collection.targets) == 2
    reversed_ids = tuple(entry.task_id for entry in reversed(collection.targets))
    assert read_collection(path, reversed_ids).targets == collection.targets
    elastic = read_collection(path, (collection.references[0].task_id,))
    assert elastic.targets == collection.references
    assert elastic.selection(elastic.targets[0].task_id).response.elastic
    request = coverage_for_dates(
        observations().time, 8, TimePolicy(31557600.0, 1890, 2), (collection.collection,)
    )
    assert request.degrees == tuple(range(1, 9))
    assert request.minimum_hz > 0
    assert request.maximum_period_years > 250
    selection = collection.selection(collection.targets[0].task_id)
    verify_coverage(selection, request, "fixture")

    with pytest.raises(ValueError, match="degree 1 requires"):

        verify_coverage(selection, replace(request, maximum_period_years=1e9), "fixture")

    with pytest.raises(ValueError, match="missing"):

        read_collection(path, ("alna-absent",))


def test_sparse_certified_degree_coverage(tmp_path: Path) -> None:
    """
    Accepts certified degree brackets and expands the selected reference without extrapolation.
    """

    collection = read_collection(synthetic_collection(tmp_path, (1, 2, 4, 8)))
    selection = collection.selection(collection.targets[0].task_id)
    request = coverage_for_dates(
        observations().time, 8, TimePolicy(31557600.0, 1890, 2), (collection.collection,)
    )
    verify_coverage(selection, request, "sparse")
    original = EwhReference(
        xr.DataArray(np.zeros(8), dims="degree", coords={"degree": np.arange(1, 9)}),
        6371000,
        5514,
        1000,
        selection.response.model,
        REFERENCE_FRAME,
    )
    reference = selected_reference(original, selection)
    np.testing.assert_array_equal(reference.load_potential.degree, np.arange(1, 9))

    with pytest.raises(ValueError, match="bracketing"):

        verify_coverage(selection, replace(request, degrees=tuple(range(1, 10))), "sparse")


@pytest.mark.parametrize("damage", ["incomplete", "missing", "order", "frame", "bytes", "attempt"])
def test_collection_rejects_damage(tmp_path: Path, damage: str) -> None:
    """
    Never reduces the requested inventory or accepts changed completion/numerical evidence.
    """

    path = synthetic_collection(tmp_path)
    record = mapping(read_json(path))
    ids = record["load_target_ids"]
    assert isinstance(ids, list)
    target = str(ids[0])

    if damage == "incomplete":

        record["complete"] = False
        atomic_json(path, record, replace=True)

    elif damage == "missing":

        record["entries"] = []
        atomic_json(path, record, replace=True)

    elif damage == "order":

        record["load_target_ids"] = list(reversed(ids))
        atomic_json(path, record, replace=True)

    elif damage == "bytes":

        (tmp_path / f"attempts/{target}/attempt-one/result/{target}.json").write_text("{}")

    elif damage == "attempt":

        (tmp_path / f"attempts/{target}/attempt-one/completion.json").write_text("{}")

    else:

        completion_path = tmp_path / f"completions/{target}.json"
        value = mapping(read_json(completion_path))
        value["frame"] = "CF"
        atomic_json(completion_path, value, replace=True)

    with pytest.raises(ValueError):

        read_collection(path)


def test_monthly_coarse_preparation_retains_support_and_flags() -> None:
    """
    Retains original monthly variations, Gregorian epochs and binary flags without diagnostic crop.
    """

    source = observations()
    prepared = prepare_observations(source, coarse_policy(), "interpolated")
    np.testing.assert_array_equal(prepared.time, source.time)
    np.testing.assert_array_equal(prepared.ewh, source.ewh)
    np.testing.assert_array_equal(prepared.interpolated, source.interpolated)
    assert prepared.time.values[0] < np.datetime64("2003-01-01")
    assert prepared.time.values[-1] > np.datetime64("2023-01-01")


def test_geographic_mask_boundary_and_area(tmp_path: Path) -> None:
    """
    Evaluates geographic polygons directly, including land boundaries, without mask interpolation.
    """

    geo = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-170, -20], [-90, -20], [-90, 20], [-170, 20], [-170, -20]]],
                },
            }
        ],
    }
    source = pin(tmp_path / "land.geojson", geo).source(tmp_path)
    masks = geographic_masks(source, coarse_policy(), 6371000)
    assert masks.ocean.sel(lat=0, lon=-170).item() == 0
    assert masks.ocean.sel(lat=0, lon=-90).item() == 0
    assert masks.ocean.sel(lat=0, lon=-70).item() == 1
    np.testing.assert_allclose(masks.cell_area_m2.sum(), 4 * np.pi * 6371000**2)


@pytest.mark.parametrize("relative", ["../x", "/absolute", "x//y", "x/../y", "x\\y"])
def test_owned_path_safety(tmp_path: Path, relative: str) -> None:
    """
    Rejects paths that could escape or ambiguously name owned inputs.
    """

    with pytest.raises(ValueError):

        owned_path(tmp_path, relative)


def test_duplicate_json_and_live_lock(tmp_path: Path) -> None:
    """
    Rejects duplicate JSON keys and preserves live kernel ownership without stale-PID heuristics.
    """

    path = tmp_path / "duplicate.json"
    path.write_text('{"value":1,"value":2}', encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate"):

        read_json(path)

    with study_lock(tmp_path, "fixture"):

        with pytest.raises(BlockingIOError), study_lock(tmp_path, "fixture"):

            pytest.fail("Live lock must remain exclusive.")

    with study_lock(tmp_path, "fixture"):

        assert (tmp_path / "locks/fixture.lock").exists()


def preparation_recipe(root: Path) -> LoadStudyRecipe:
    """
    Connects pinned degree-eight producer fixtures and bundled historical inputs to a real recipe.
    """

    collection_path = synthetic_collection(root / "alna")
    dataset = observations()
    source_path = root / "observations.nc"
    dataset.to_netcdf(source_path)
    source = replace(file_ref(source_path, root, "observations"), path=str(source_path))
    geometry = pin(
        root / "land.geojson",
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[-150, -40], [-50, -40], [-50, 40], [-150, 40], [-150, -40]]
                        ],
                    },
                }
            ],
        },
    )
    evidence = pin(root / "corrections.json", {"TN-14": True, "GIA": True})
    declaration = {
        "schema": "load.study.producer/v1",
        "units": "mm",
        "reference_frame": "CF",
        "normalization": "4pi",
        "condon_shortley_phase": False,
        "longitude_direction": "east",
        "harmonic_limit": 8,
        "grid": {
            "latitudes": dataset.lat.values.tolist(),
            "longitudes": dataset.lon.values.tolist(),
        },
        "dates": dataset.time.values.astype("datetime64[s]").astype(str).tolist(),
        "interpolation_variable": "interpolated",
        "mask_source": wire(geometry),
        "upstream_corrections": [
            {"name": name, "applied": True, "evidence": wire(evidence)} for name in ("TN-14", "GIA")
        ],
        "conventional_pole_model": IERS_POLE_MODEL,
        "correction_provenance": "synthetic conventional correction removed",
        "ocean_pole_correction_provenance": "synthetic upstream ocean correction retained",
        "ddk": 7,
    }
    declarations = pin(root / "declarations.json", declaration)
    producer = pin(root / "producer.json", {"filled_mssa": {"declaration": declaration}})
    reference_path = root / "reference.nc"
    xr.Dataset(
        {"load_k": ("degree", np.zeros(8), {"units": "1"})}, coords={"degree": np.arange(1, 9)}
    ).to_netcdf(reference_path)
    reference = replace(file_ref(reference_path, root, "reference"), path=str(reference_path))
    collection_ref = replace(
        file_ref(collection_path, collection_path.parent, "collection"), path=str(collection_path)
    )
    recipe = fixture_wire()["load_recipe"]
    assert isinstance(recipe, dict)
    historical = {
        source.role: wire(
            FileRef(
                str(source.path),
                source.sha256,
                source.size_bytes,
                source.role,
                source.citation,
                source.transformations,
            )
        )
        for source in bundled_sources()
        if source.role in ("frederikse_csv", "pole_c01")
    }
    recipe.update(
        {
            "collection": wire(collection_ref),
            "target_ids": "all",
            "spatial": wire(coarse_policy()),
            "time": wire(TimePolicy(31557600.0, 1890, 2)),
            "lia": [
                {
                    "name": "off",
                    "enabled": False,
                    "start_year": None,
                    "end_year": None,
                    "amplitude_mm": 0.0,
                }
            ],
            "frederikse": ["mean"],
            "products": [
                {
                    "selector": "filled_mssa",
                    "source": wire(source),
                    "producer_record": wire(producer),
                    "declarations": wire(declarations),
                    "ewh_reference": {
                        "source": wire(reference),
                        "variable": "load_k",
                        "earth_radius_m": 6371000.0,
                        "earth_density_kg_m3": 5514.0,
                        "water_density_kg_m3": 1000.0,
                        "reference_frame": "CF",
                    },
                }
            ],
            "product_modes": [
                {"product": "filled_mssa", "mode": mode} for mode in ("trend", "monthly")
            ],
            "sources": {
                **historical,
                "spatial_geometry": wire(geometry),
                "ddk5_kernel": wire(evidence),
                "ddk7_kernel": wire(evidence),
            },
        }
    )
    return decode(LoadStudyRecipe, mapping(json.loads(json.dumps(recipe))))


def test_real_preparation_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prepares coarse trend/monthly manifests with real histories and explicit logical mapping.
    """

    recipe = preparation_recipe(tmp_path)
    seen_levels = []

    def kernel_reader(unused_source: object, level: int) -> xr.Dataset:
        """
        Isolates optional pinned DDK provisioning from preparation's history/response validation.
        """

        seen_levels.append(level)
        return xr.Dataset()

    monkeypatch.setattr(studies, "load_ddk_kernel", kernel_reader)
    root = tmp_path / "study"
    plan = studies.plan_study(recipe)
    assert plan.task_count == 4 and not plan.pending_errors
    study = studies.prepare_study(recipe, root)
    assert len(study.task_ids) == 4
    assert seen_levels == [7] * 2
    assert studies.study_status(root).state == "prepared"
    original_records = {path: path.read_bytes() for path in (root / "tasks").glob("*.json")}
    resumed = studies.prepare_study(recipe, root)
    assert resumed.task_ids == study.task_ids
    assert all(path.read_bytes() == value for path, value in original_records.items())

    for task_id, manifest in zip(study.task_ids, study.manifests, strict=True):

        (spec,) = jobs.read_manifest(manifest)
        assert spec.task_id == task_id
        assert spec.inputs.input_ewh_reference.reference_frame == "CF"
        assert spec.inputs.selected_ewh_reference.reference_frame == REFERENCE_FRAME
        record = mapping(read_json(root / f"tasks/{task_id}.json"))
        assert record["manifest_task_id"] == task_id

    with pytest.raises(ValueError, match="immutable"):

        studies.prepare_study(replace(recipe, study="changed"), root)


def test_missing_collection_remains_pending(tmp_path: Path) -> None:
    """
    Reports unresolved dependencies without producing a reduced successful study or writing outputs.
    """

    recipe = preparation_recipe(tmp_path)
    recipe = replace(
        recipe, collection=replace(recipe.collection, path=str(tmp_path / "missing.json"))
    )
    plan = studies.plan_study(recipe)
    assert plan.pending_errors
    root = tmp_path / "unwritten-study"

    with pytest.raises(ValueError, match="Pending"):

        studies.prepare_study(recipe, root)

    assert not root.exists()


def response_model(
    task_id: str,
    periods: dict[str, list[float]],
    components: dict[str, bool],
    structure: dict[str, object],
) -> dict[str, object]:
    """
    Builds finite synthetic arrays with the exact ALNA degree-one structural zeros.
    """

    real = {}
    imag = {}

    for degree, samples in periods.items():

        values = np.zeros((len(samples), 3, 3))
        values[:, 0, 0] = -1.0
        values[:, 0, 1] = 0.1

        if degree != "1":

            values[:, 0, 2] = -0.2
            values[:, 1:, :] = np.eye(3)[1:, :]

        real[degree] = values.tolist()
        imag[degree] = np.zeros_like(values).tolist()

    model = {
        "name": task_id,
        "solid_earth_parameters": {
            "compute_partials": False,
            "model": {"component_parameters": components, "structure_parameters": structure},
        },
        "layer_models": [],
        "love_numbers": {"real": real, "imag": imag},
    }
    return model


def publish_task(
    root: Path,
    task_id: str,
    science: dict[str, object],
    periods: dict[str, list[float]],
    components: dict[str, bool],
    structure: dict[str, object],
) -> None:
    """
    Publishes synthetic task and winning completion evidence together.
    """

    model = response_model(task_id, periods, components, structure)
    base = pin(root / f"models/{task_id}.json", model)
    period = pin(root / f"period_tab_per_degree/{task_id}.json", periods)
    parameter = pin(root / f"parameter_lines/{task_id}.jsonl", {})
    task = {
        "schema": "alna.study.task/v1",
        "task_id": task_id,
        **science,
        "compatibility": {
            "elastic_structure_sha256": "f" * 64,
            "compared_fields": ["synthetic"],
        },
        "base_model": wire(replace(base, path=f"models/{task_id}.json")),
        "parameter_line": wire(replace(parameter, path=f"parameter_lines/{task_id}.jsonl")),
        "period_table": wire(replace(period, path=f"period_tab_per_degree/{task_id}.json")),
        "expected_output": f"attempts/{task_id}/<attempt_id>/result/{task_id}.json",
    }
    atomic_json(root / f"tasks/{task_id}.json", task)
    model_path = root / f"attempts/{task_id}/attempt-one/result/{task_id}.json"
    atomic_json(model_path, model)
    completion = {
        "schema": "alna.study.completion/v1",
        "task_id": task_id,
        "task_sha256": digest(task),
        "attempt_id": "attempt-one",
        "model": wire(file_ref(model_path, root, "model")),
        **{
            key: task[key]
            for key in (
                "period_table parameters components elastic_reference_id compatibility"
            ).split()
        },
        "structure": structure,
        "boundaries": ["load", "shear", "potential"],
        "response_components": ["h", "l", "k"],
        "frame": REFERENCE_FRAME,
        "verification": {
            "verified_at": "2026-11-12T00:00:00+00:00",
            "verifier_identity": "e" * 64,
            "compute_tides": False,
            "compute_partials": False,
            "degrees": sorted(int(degree) for degree in periods),
            "samples_per_degree": {key: len(value) for key, value in periods.items()},
            "finite_response": True,
            "shape_verified": True,
            "source_hashes_verified": True,
        },
        "measurements": {},
    }
    atomic_json(root / f"attempts/{task_id}/attempt-one/completion.json", completion)
    atomic_json(root / f"completions/{task_id}.json", completion)


def identity_kernel(unused_source: object, level: int) -> xr.Dataset:
    """
    Supplies a labelled identity DDK operator to isolate optional binary-resource provisioning.
    """

    return xr.Dataset(
        {
            "matrix": (
                ("cs", "order", "output_degree", "input_degree"),
                np.broadcast_to(np.eye(9), (2, 9, 9, 9)).copy(),
            )
        },
        coords={
            "cs": ["C", "S"],
            "order": np.arange(9),
            "output_degree": np.arange(9),
            "input_degree": np.arange(9),
        },
        attrs={
            "level": level,
            "domain": "dimensionless Stokes",
            "orientation": "output_degree,input_degree",
            "low_degrees": "0 and 1 unchanged",
        },
    )


def local_request() -> execution.ExecutionRequest:
    """
    Requests explicit small synthetic batches without defining a production default.
    """

    return execution.ExecutionRequest(
        "serial",
        1,
        1,
        False,
        True,
        True,
        (128, 1024, 128),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def slurm_request() -> execution.ExecutionRequest:
    """
    Shares explicit synthetic scheduler resources across single and grouped submission tests.
    """

    return replace(
        local_request(),
        backend="slurm",
        account="fixture-account",
        max_running=2,
        walltime="00:10:00",
        memory="1G",
    )


def test_status_rejects_changed_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Rejects unknown versions/fields in persisted study and task records before execution.
    """

    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    study = studies.prepare_study(preparation_recipe(tmp_path), tmp_path / "study")
    metadata_path = study.root / "study.json"
    metadata = mapping(read_json(metadata_path))
    atomic_json(metadata_path, {**metadata, "schema": "study.record/unknown"}, replace=True)

    with pytest.raises(ValueError, match="schema"):

        studies.study_status(study.root)

    atomic_json(metadata_path, metadata, replace=True)
    task_path = study.root / "tasks" / f"{study.task_ids[0]}.json"
    task = mapping(read_json(task_path))
    atomic_json(task_path, {**task, "unexpected": True}, replace=True)

    with pytest.raises(ValueError, match="fields"):

        studies.study_status(study.root)


def test_producer_recipe_canonical_digest() -> None:
    """
    Matches actual ALNA frozen recipes without discarding scientific coefficient changes.
    """

    normalized = {
        "schema": "alna.study.recipe/v1",
        "rheologies": [
            {
                "name": "target",
                "parameters": [{"symbol": "a", "value": 1.0}, {"symbol": "z", "value": 2.0}],
            }
        ],
        "elastic_references": [{"name": "control", "parameters": []}],
    }
    stored = json.loads(json.dumps(normalized))
    stored["rheologies"][0].update(profiles=None, model=None)
    stored["rheologies"][0]["parameters"].reverse()
    stored["elastic_references"][0].update(profiles=None, model=None)
    assert producer_recipe_digest(stored) == digest(normalized)
    stored["rheologies"][0]["parameters"][0]["value"] = 3.0
    assert producer_recipe_digest(stored) != digest(normalized)
