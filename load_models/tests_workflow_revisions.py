"""
Checks safe configuration replacement and retained execution revisions under one study name.
"""

from pathlib import Path

import pytest
import xarray as xr
from tests_studies import preparation_recipe

from load_models import jobs, studies, workflow_inputs
from load_models.products import runtime_identity
from load_models.study_records import atomic_json, read_json, wire
from load_models.workflow_inputs import SourceLocations
from load_models.workflow_revisions import activate_revision, current_revision, prepare_revision


def test_revision_selection_and_preservation(tmp_path: Path) -> None:
    """
    Reuses exact bindings and retains historical roots, changed configurations and runtime variants.
    """

    legacy = tmp_path / "study.json"
    legacy.write_text("old study")
    assert current_revision(tmp_path) == tmp_path
    first = prepare_revision(tmp_path, {"model": "one"}, {"runtime": "one"})
    assert prepare_revision(tmp_path, {"model": "one"}, {"runtime": "one"}) == first
    activate_revision(tmp_path, first)
    assert current_revision(tmp_path) == first
    changed = prepare_revision(tmp_path, {"model": "two"}, {"runtime": "one"})
    runtime = prepare_revision(tmp_path, {"model": "two"}, {"runtime": "two"})
    assert len({first, changed, runtime}) == 3
    assert current_revision(tmp_path) == first
    activate_revision(tmp_path, runtime)
    assert current_revision(tmp_path) == runtime
    assert legacy.read_text() == "old study"
    assert (first / "revision.json").exists()

    with pytest.raises(ValueError, match="belong"):

        activate_revision(tmp_path, tmp_path / "outside")

    (runtime / "revision.json").write_text("{}")

    with pytest.raises(ValueError):

        current_revision(tmp_path)


def test_input_regeneration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Updates the template alias only after successful regeneration, retaining earlier input bytes.
    """

    resources = tmp_path / "toolbox/data/resources"
    kernels = resources / "filter/DDK"
    kernels.mkdir(parents=True)
    (resources / "love_numbers").mkdir()
    policy = tmp_path / "policy.json"
    inventory = tmp_path / "inventory.json"

    for path in (
        policy,
        inventory,
        kernels / "DDK5.ddk",
        kernels / "DDK7.ddk",
        resources / "love_numbers/Load_Love2_CF.dat",
    ):

        path.write_text("first")
    monkeypatch.setattr(workflow_inputs, "bundled_sources", lambda: ())
    monkeypatch.setattr(workflow_inputs, "runtime_identity", lambda: {"version": "one"})

    def write_template(root: Path, locations: SourceLocations, unused_native: bool) -> Path:
        """
        Substitutes input adaptation while exercising real revision and alias publication.
        """

        if locations.policy.read_text() == "invalid":

            raise ValueError("Invalid policy.")
        path = root / "load-template.json"
        atomic_json(path, {"policy": locations.policy.read_text()})
        return path

    monkeypatch.setattr(workflow_inputs, "write_template", write_template)
    locations = SourceLocations(inventory, tmp_path / "mission", kernels, policy)
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "load-template.json").write_text('{"policy":"legacy"}')
    alias = workflow_inputs.prepare_template(root, locations)
    first = current_revision(root)
    original = (first / "load-template.json").read_bytes()
    assert workflow_inputs.prepare_template(root, locations) == alias
    assert current_revision(root) == first
    policy.write_text("second")
    workflow_inputs.prepare_template(root, locations)
    assert current_revision(root) != first
    assert read_json(alias) == {"policy": "second"}
    assert (first / "load-template.json").read_bytes() == original
    selected = current_revision(root)
    policy.write_text("invalid")

    with pytest.raises(ValueError, match="Invalid policy"):

        workflow_inputs.prepare_template(root, locations)

    assert current_revision(root) == selected
    assert read_json(alias) == {"policy": "second"}


def test_real_study_revisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prepares actual synthetic manifests twice and keeps changed runtime bindings in separate roots.
    """

    recipe = preparation_recipe(tmp_path)
    monkeypatch.setattr(
        studies, "load_ddk_kernel", lambda unused_source, unused_level: xr.Dataset()
    )
    named = tmp_path / "named"
    first = prepare_revision(named, wire(recipe), runtime_identity())
    study = studies.prepare_study(recipe, first)
    activate_revision(named, first)
    records = {path: path.read_bytes() for path in (first / "tasks").glob("*.json")}
    assert studies.prepare_study(recipe, first).task_ids == study.task_ids
    changed_runtime = {**runtime_identity(), "revision_test": "new"}
    monkeypatch.setattr(studies, "runtime_identity", lambda: changed_runtime)
    monkeypatch.setattr(jobs, "runtime_identity", lambda: changed_runtime)
    second = prepare_revision(named, wire(recipe), changed_runtime)
    assert second != first
    revised = studies.prepare_study(recipe, second)
    assert revised.manifests[0].name != study.manifests[0].name
    activate_revision(named, second)
    assert revised.task_ids == study.task_ids
    assert current_revision(named) == second
    assert all(path.read_bytes() == content for path, content in records.items())
