"""
Exercises strict study planning and immutable preparation.
"""

import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from alna.collections import object_record
from alna.constants import LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH
from alna.load_solid_earth_model import load_solid_earth_numerical_model
from alna.solid_earth_model import SolidEarthNumericalModel
from alna.studies import model_inputs, plan_study, prepare_study, read_recipe, study_status
from alna.study_models import elastic_evidence
from alna.study_records import (
    RECIPE,
    AlnaRecipe,
    Parameter,
    atomic_json,
    canonical,
    file_hash,
    owned_path,
    study_lock,
)
from symbolic_base_models import MODELS
from symbolic_base_models.execution import ExecutionRequest


def study_recipe(tmp_path: Path) -> AlnaRecipe:
    """
    Builds a coarse explicit recipe from the shipped scientific profile sources.
    """

    profiles = {}

    for part, name in MODELS.items():

        path = LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_PATH[part] / f"{name}.json"
        profiles[part] = {
            "path": str(path),
            "sha256": file_hash(path),
            "size_bytes": path.stat().st_size,
            "role": f"{part} profile",
            "citation": "ALNA shipped profile",
            "transformations": [],
        }

    value = {
        "schema": "alna.study.recipe/v1",
        "study": "coarse-w3",
        "profiles": profiles,
        "model": {
            "radius_unit_m": 6371000.0,
            "optional_crust_values": False,
            "structure": {
                "dynamic_term": False,
                "i_layer_icb": None,
                "i_layer_cmb": None,
            },
        },
        "integration": {
            "minimal_radius_m": 1000.0,
            "high_degrees_radius_sensibility": 1e-4,
            "minimal_layer_radius_factor": 1.0,
            "atol": 1e-12,
            "rtol": 1e-8,
            "compute_tides": False,
            "compute_partials": False,
        },
        "periods_years": {str(degree): [0.01, 10000.0] for degree in range(1, 9)},
        "elastic_references": [{"name": "elastic", "parameters": []}],
        "rheologies": [
            {
                "name": "maxwell",
                "parameters": [],
                "elastic_reference": "elastic",
                "components": {
                    "viscous_component": True,
                    "transient_component": False,
                },
            }
        ],
    }
    path = tmp_path / "recipe.json"
    atomic_json(path, value)
    return read_recipe(path)


def execution_request(backend: str = "serial", dry_run: bool = False) -> ExecutionRequest:
    """
    Selects bounded local execution with resource measurements.
    """

    return ExecutionRequest(
        backend,
        2 if backend == "parallel" else 1,
        1,
        dry_run,
        True,
        True,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def test_plan_identity_and_decode(tmp_path: Path) -> None:
    """
    Separates scientific identity from source locations, labels and physical float spelling.
    """

    recipe = study_recipe(tmp_path)
    plan = plan_study(recipe)
    assert plan.task_count == 2
    assert plan.tasks[0].kind == "reference"
    assert plan.tasks[1].elastic_reference_id == plan.tasks[0].task_id
    assert plan_study(replace(recipe, study="renamed")).tasks == plan.tasks
    assert all(not path.name.startswith("models") for path in tmp_path.iterdir())
    malformed = asdict(recipe)
    malformed["unexpected"] = True

    with pytest.raises(ValueError):

        RECIPE.validate_json(canonical(malformed))

    malformed = asdict(recipe)
    malformed["integration"]["compute_partials"] = True

    with pytest.raises(ValueError):

        RECIPE.validate_json(canonical(malformed))


@pytest.mark.parametrize("relative", ["../bad", "/bad", "a//b", "a/./b", "a\\b"])
def test_unsafe_owned_paths(tmp_path: Path, relative: str) -> None:
    """
    Rejects traversal and noncanonical portable paths.
    """

    with pytest.raises(ValueError):

        owned_path(tmp_path, relative)


def test_prepare_and_retry(tmp_path: Path) -> None:
    """
    Freezes owned inputs and refuses another recipe without replacing existing artifacts.
    """

    recipe = study_recipe(tmp_path)
    study = prepare_study(recipe, tmp_path / "study")
    before = (study.root / "study.json").read_bytes()
    assert prepare_study(recipe, study.root) == study
    assert (study.root / "study.json").read_bytes() == before
    assert study_status(study.root).state == "prepared"

    with pytest.raises(ValueError, match="different recipe"):

        prepare_study(replace(recipe, study="different"), study.root)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "nan", "boolean", "periods", "bounded", "reference"]
)
def test_malformed_recipes(tmp_path: Path, mutation: str) -> None:
    """
    Rejects duplicate keys, nonfinite values, false numerical types and incomplete assumptions.
    """

    recipe = study_recipe(tmp_path)
    data = asdict(recipe)

    if mutation == "duplicate":

        (tmp_path / "bad.json").write_text('{"schema":1,"schema":2}', encoding="utf-8")

        with pytest.raises(ValueError, match="Duplicate JSON key"):

            read_recipe(tmp_path / "bad.json")

        return

    if mutation == "nan":

        content = canonical(data).replace(b'"atol":1e-12', b'"atol":NaN')

        with pytest.raises(ValueError):

            RECIPE.validate_json(content)

        return

    if mutation == "boolean":

        data["integration"]["rtol"] = True

    elif mutation == "periods":

        data["periods_years"]["1"] = [1.0, 1.0]

    elif mutation == "bounded":

        data["rheologies"][0]["components"]["bounded_attenuation_functions"] = True

    else:

        data["rheologies"][0]["elastic_reference"] = "missing"

    with pytest.raises(ValueError):

        RECIPE.validate_json(canonical(data))


def test_prepare_interrupted_and_source_verification(tmp_path: Path) -> None:
    """
    Resumes incomplete preparation and fails on altered immutable scientific inputs.
    """

    recipe = study_recipe(tmp_path)
    study = prepare_study(recipe, tmp_path / "study")
    task_path = study.root / "tasks" / f"{study.task_ids[-1]}.json"
    original = task_path.read_bytes()
    task_path.unlink()
    assert prepare_study(recipe, study.root) == study
    assert task_path.read_bytes() == original
    profile = next((study.root / "profiles").glob("*.json"))
    profile.write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="Conflicting owned snapshot"):

        prepare_study(recipe, study.root)


def test_parameter_registry_and_elastic_compatibility(tmp_path: Path) -> None:
    """
    Requires valid physical units and explicitly matched elastic coefficients.
    """

    recipe = study_recipe(tmp_path)
    data = asdict(recipe)
    data["rheologies"][0]["parameters"] = [{"symbol": "unknown", "value": 1.0, "unit": "1"}]

    with pytest.raises(ValueError, match="Unknown parameter"):

        prepare_study(RECIPE.validate_json(canonical(data)), tmp_path / "invalid")

    study = prepare_study(recipe, tmp_path / "valid")
    task = object_record(study.root / "tasks" / f"{study.task_ids[0]}.json")
    base = task["base_model"]
    assert isinstance(base, dict) and isinstance(base["path"], str)
    model = object_record(study.root / base["path"])
    layers = model["layer_models"]
    assert isinstance(layers, list) and isinstance(layers[0], dict)
    symbols = layers[0]["parameter_symbols"]
    assert isinstance(symbols, dict)
    density = symbols[r"\rho_0"]
    assert isinstance(density, list) and isinstance(density[0], str)
    polynomial_values = layers[0]["polynomials"]
    assert isinstance(polynomial_values, dict)
    density_values = polynomial_values[r"\rho_0"]
    assert isinstance(density_values, list) and isinstance(density_values[0], (int, float))
    unchanged = replace(
        recipe.rheologies[0],
        parameters=(Parameter(density[0], float(density_values[0]), "kg m-3"),),
    )
    prepare_study(replace(recipe, rheologies=(unchanged,)), tmp_path / "unchanged-density")
    row = replace(recipe.rheologies[0], parameters=(Parameter(density[0], 14000.0, "kg m-3"),))

    with pytest.raises(ValueError, match="Incompatible elastic reference"):

        prepare_study(replace(recipe, rheologies=(row,)), tmp_path / "mismatched")


def test_cross_process_lock(tmp_path: Path) -> None:
    """
    Establishes local process exclusion and persistent lock files without claiming cross-node proof.
    """

    with study_lock(tmp_path, "task"):

        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import fcntl,sys; f=open(sys.argv[1], 'a+b'); "
                "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)",
                str(tmp_path / "locks/task.lock"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode != 0
        assert "BlockingIOError" in completed.stderr

    with study_lock(tmp_path, "task", blocking=False):

        assert (tmp_path / "locks/task.lock").is_file()


def test_w1_identity_freeze() -> None:
    """
    Matches frozen synthetic W1 scientific identities without treating their files as real inputs.
    """

    fixture = object_record(
        Path(__file__).resolve().parents[1] / "docs/examples/load_pipeline_w1.json"
    )
    recipe = RECIPE.validate_json(canonical(fixture["alna_recipe"]))
    plan = plan_study(recipe)
    task = fixture["alna_task"]
    collection = fixture["collection"]
    assert isinstance(task, dict) and isinstance(collection, dict)
    assert plan.recipe_sha256 == task["recipe_sha256"]
    assert [selection.task_id for selection in plan.tasks] == collection["requested_task_ids"]
    assert plan.tasks[1].task_id == task["task_id"]


def test_prepare_crash_before_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Leaves no truncated prepared model after an interrupted serializer and resumes preparation.
    """

    recipe = study_recipe(tmp_path)
    root = tmp_path / "interrupted-prepare"

    def interrupted_save(model: object, path: Path) -> None:
        """
        Simulates interruption inside the existing ALNA serializer.
        """

        assert isinstance(model, SolidEarthNumericalModel)
        (path / f"{model.name}.json").write_text("{partial", encoding="utf-8")
        raise RuntimeError("Interrupted serializer.")

    with monkeypatch.context() as scoped:

        scoped.setattr(SolidEarthNumericalModel, "save", interrupted_save)

        with pytest.raises(RuntimeError, match="Interrupted serializer"):

            prepare_study(recipe, root)

    assert not list((root / "models").glob("*.json"))
    assert prepare_study(recipe, root).task_ids


def test_sigterm_unwinds_worker_guard() -> None:
    """
    Checks termination unwinding in an isolated process without killing the test runner.
    """

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,signal; "
            "from alna.study_records import interruption_guard; "
            "guard=interruption_guard(); guard.__enter__(); os.kill(os.getpid(), signal.SIGTERM)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 143


def test_elastic_load_target_period_association(tmp_path: Path) -> None:
    """
    Emits a single explicit elastic sample for rheology targets as well as reference controls.
    """

    recipe = study_recipe(tmp_path)
    target = recipe.rheologies[0]
    components = replace(target.components, viscous_component=False, transient_component=False)
    elastic = replace(target, name="elastic-target", components=components)
    plan = plan_study(replace(recipe, rheologies=(elastic, target)))
    assert all(len(periods) == 1 for periods in plan.tasks[1].periods_years.values())
    assert all(len(periods) == 2 for periods in plan.tasks[2].periods_years.values())


def test_elastic_evidence_preserves_prepared_model(tmp_path: Path) -> None:
    """
    Computes reference association without changing rheology flags, layers or symbolic state.
    """

    recipe = study_recipe(tmp_path)
    study = prepare_study(recipe, tmp_path / "study")
    selection = plan_study(recipe).tasks[1]
    model = load_solid_earth_numerical_model(selection.task_id, study.root / "models")
    before = model_inputs(model)
    evidence = elastic_evidence(model, selection)
    assert model_inputs(model) == before
    assert evidence["schema"] == "alna.elastic.structure/v2"
