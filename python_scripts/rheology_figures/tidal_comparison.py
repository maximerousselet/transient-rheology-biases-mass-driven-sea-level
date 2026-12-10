"""
Computes or reuses a recipe-pinned ALNA comparison through the certified study interface.
"""

import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field

from alna.constants import LOCAL_SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH as PROFILE_ROOT
from alna.frozen_studies import run_study
from alna.parameters import SolidEarthParameters
from alna.studies import prepare_study, read_recipe
from alna.study_models import plan_study
from alna.study_records import atomic_json, digest, file_hash, runtime_identity, study_lock
from alna.tidal_comparison import ALPHA_SYMBOL, build_comparison_model
from load_models.response_io import load_response
from load_models.study_collection import read_collection
from symbolic_base_models import output_directory
from symbolic_base_models.execution import ExecutionRequest

__all__ = [
    "integrated_comparison",
    "default_comparison",
    "ComparisonRecipe",
    "compute_default_comparison",
    "comparison_dataset",
]

COMPARISONS: dict[str, xr.Dataset] = {}


def integrated_comparison(
    recipe_path: Path,
    memory: dict[str, xr.Dataset] | None = None,
) -> xr.Dataset:
    """
    Reuses exact recipe/runtime matches in memory, then certified persistent study products.
    """

    recipe = read_recipe(recipe_path.resolve())
    plan = plan_study(recipe)
    targets = [task for task in plan.tasks if task.kind == "rheology"]

    if len(targets) != 1:

        raise ValueError("The tidal comparison recipe must select exactly one rheology.")

    identity = digest({"recipe": plan.recipe_sha256, "runtime": runtime_identity()})
    cache = COMPARISONS if memory is None else memory

    if identity in cache:

        return cache[identity].copy(deep=True)

    root = output_directory("alna", usage="scripts") / "tidal_comparison" / identity
    study = prepare_study(recipe, root)
    request = ExecutionRequest(
        backend="serial",
        workers=1,
        cpus_per_task=1,
        dry_run=False,
        wait=True,
        measure_resources=True,
        batches=None,
        max_running=None,
        account=None,
        partition=None,
        walltime=None,
        memory=None,
        python_module=None,
        export_script=None,
    )
    status = run_study(study, request)

    if status.state != "completed":

        raise RuntimeError("The tidal comparison ALNA study did not complete.")

    collection = read_collection(root / "collection.json")
    response = load_response(collection.selection(targets[0].task_id))
    response.attrs.update(
        comparison_identity=identity,
        comparison_recipe_sha256=plan.recipe_sha256,
        comparison_q_profile_sha256=targets[0].profiles.attenuation.sha256,
        comparison_source=str(root),
    )
    cache[identity] = response.copy(deep=True)
    return response


class ComparisonRecipe(BaseModel):
    """
    Pins the uniform-mantle comparison and the requested physical alpha derivative.
    """

    model_config = ConfigDict(extra="forbid")
    alpha: float = Field(gt=0, lt=1)
    attenuation: Literal["Resovsky", "PREM"]
    period_count: int = Field(ge=2)
    period_min_years: float = Field(gt=0)
    period_max_years: float = Field(gt=0)
    parameters: SolidEarthParameters


def comparison_dataset(archive: Path, attributes: dict[str, str]) -> xr.Dataset:
    """
    Loads finite native samples, their physical alpha partials and the matched elastic response.
    """

    with np.load(archive, allow_pickle=False) as data:

        response = data["real"] + 1j * data["imag"]
        partial = data["partial_real"] + 1j * data["partial_imag"]
        elastic = data["elastic_real"] + 1j * data["elastic_imag"]
        periods = np.asarray(data["periods"], dtype=np.float64)

    if not all(np.isfinite(values).all() for values in (response, partial, elastic)):

        raise ValueError("The integrated comparison contains non-finite Love numbers or partials.")

    return xr.Dataset(
        {
            "response": (("sample", "boundary", "component"), response),
            "alpha_partial": (("sample", "boundary", "component"), partial),
            "elastic": (("elastic_degree", "boundary", "component"), elastic),
        },
        coords={
            "degree": ("sample", np.full(periods.size, 2)),
            "period_years": ("sample", periods),
            "elastic_degree": [2],
            "boundary": ["load", "shear", "potential"],
            "component": ["h", "l", "k"],
        },
        attrs=attributes,
    )


def compute_default_comparison(recipe: ComparisonRecipe, attempt: Path) -> Path:
    """
    Integrates the full degree-two response and shared mantle-alpha partial without tide exports.
    """

    periods = np.geomspace(recipe.period_min_years, recipe.period_max_years, recipe.period_count)
    model = build_comparison_model(recipe.parameters, recipe.alpha, recipe.attenuation)
    model.compute_love_numbers(
        {2: periods},
        parameters_to_invert={ALPHA_SYMBOL: recipe.alpha},
        path=attempt / "anelastic",
        format_name=False,
    )
    elastic = build_comparison_model(recipe.parameters, recipe.alpha, recipe.attenuation)
    elastic.solid_earth_parameters.compute_partials = False
    elastic.solid_earth_parameters.model.component_parameters.transient_component = False
    elastic.compute_love_numbers({2: periods[:1]}, path=attempt / "elastic", format_name=False)
    archive = attempt / "comparison.npz"
    np.savez(
        archive,
        periods=periods,
        real=model.love_numbers["real"][2],
        imag=model.love_numbers["imag"][2],
        partial_real=model.love_number_partials["real"][ALPHA_SYMBOL][2],
        partial_imag=model.love_number_partials["imag"][ALPHA_SYMBOL][2],
        elastic_real=elastic.love_numbers["real"][2],
        elastic_imag=elastic.love_numbers["imag"][2],
    )
    return archive


def default_comparison(memory: dict[str, xr.Dataset] | None = None) -> xr.Dataset:
    """
    Reuses the approved derivative-enabled recipe in memory or from verified persistent products.
    """

    recipe_path = Path(__file__).resolve().parents[2] / "workflow_inputs/tidal_comparison.json"
    recipe = ComparisonRecipe.model_validate_json(recipe_path.read_bytes())

    if not recipe.parameters.compute_partials or recipe.period_max_years <= recipe.period_min_years:

        raise ValueError("The comparison requires alpha partials and increasing period bounds.")

    inputs = {
        "recipe": file_hash(recipe_path),
        "producer": file_hash(Path(__file__)),
        **{
            part: file_hash(PROFILE_ROOT / part / f"{name}.json")
            for part, name in (
                ("elastic", "PREM"),
                ("attenuation", recipe.attenuation),
                ("transient", "tidal_uniform"),
            )
        },
    }
    runtime = runtime_identity()
    identity = digest({"inputs": inputs, "runtime": runtime})
    cache = COMPARISONS if memory is None else memory

    if identity in cache:

        return cache[identity].copy(deep=True)

    root = output_directory("alna", usage="scripts") / "tidal_comparison" / identity
    attributes = {
        "comparison_identity": identity,
        "comparison_source": str(root),
        "comparison_recipe_sha256": inputs["recipe"],
        "comparison_q_profile_sha256": inputs["attenuation"],
        "alpha_partial_symbol": ALPHA_SYMBOL,
    }

    with study_lock(root, "comparison"):

        completion = root / "completion.json"

        if completion.exists():

            saved = json.loads(completion.read_text(encoding="utf-8"))
            archive = root / saved["archive"]

            if file_hash(archive) != saved["sha256"]:

                raise ValueError("The cached tidal comparison checksum differs.")

        else:

            atomic_json(root / "runtime.json", runtime)
            atomic_json(root / "recipe.json", json.loads(recipe_path.read_text(encoding="utf-8")))
            attempt = root / "attempts" / uuid4().hex
            attempt.mkdir(parents=True)
            archive = compute_default_comparison(recipe, attempt)
            comparison_dataset(archive, attributes)
            atomic_json(root / "inputs.json", inputs)
            atomic_json(
                completion,
                {
                    "archive": str(archive.relative_to(root)),
                    "sha256": file_hash(archive),
                },
            )

        response = comparison_dataset(archive, attributes)

    cache[identity] = response.copy(deep=True)
    return response
