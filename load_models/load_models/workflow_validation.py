"""
Verifies completed coarse studies independently against their original scientific inputs.
"""

from pathlib import Path

import numpy as np

from .compact import validate_compact
from .comparison import pipeline_products, pipeline_studies
from .contracts import CompactRunSpec
from .histories import prepare_history
from .inputs import load_inputs
from .products import read_result
from .study_execution import task_spec, verify_completion
from .study_records import mapping, read_json
from .workflow_revisions import current_revision

__all__ = ["verify_reduced_pipeline", "verify_case"]


def verify_reduced_pipeline(root: Path, name: str) -> None:
    """
    Requires every configured full-export coarse product and rechecks original inputs.
    """

    root = current_revision(root)
    pipeline_products(root)

    for directory, recipe in pipeline_studies(root).items():

        if not directory.name.startswith(f"{name}-"):

            raise ValueError("Saved study does not belong to the requested pipeline name.")
        verify_case(directory, recipe.frederikse[0])


def verify_case(study_root: Path, case: str) -> set[tuple[str, str, str, str]]:
    """
    Reloads every winning product and compares its constraints with immutable original inputs.
    """

    tasks = mapping(read_json(study_root / "study.json"))["requested_task_ids"]

    if not isinstance(tasks, list) or not tasks:

        raise ValueError("Each configured history case requires tasks.")
    factors = set()

    for task in tasks:

        if not isinstance(task, str):

            raise ValueError("Task identities must be strings.")
        spec = task_spec(study_root, task)
        result = read_result(verify_completion(study_root, task), CompactRunSpec(spec))
        validate_compact(result)
        inputs, unused_sources = load_inputs(spec)
        history = prepare_history(spec, inputs)

        if (
            result.geometry != history.geometry
            or result.geometry.time_step_seconds != spec.settings.time.time_step_seconds
        ):

            raise ValueError("Saved geometry differs from prepared history.")
        indices = np.searchsorted(
            history.axis.coordinates.observation.values, result.payload.observations.date.values
        )

        if not np.array_equal(
            result.payload.observations.original,
            history.observations[indices].reshape(
                (-1,) + (spec.settings.spatial.harmonic_limit + 1,) * 2
            ),
            equal_nan=True,
        ):

            raise ValueError("Saved observations differ from immutable source history.")

        if result.normalization.converged != (
            abs(result.normalization.steps[-1].residual_mm_per_year)
            <= spec.settings.normalization.tolerance_mm_per_year
        ):

            raise ValueError("Saved convergence differs from the final residual.")
        record = mapping(read_json(study_root / f"tasks/{task}.json"))
        factors.add((str(record["target_id"]), str(record["product"]), case, str(record["lia"])))

    return factors
