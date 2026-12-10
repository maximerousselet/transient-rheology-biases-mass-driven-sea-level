"""
Checks comparison dispatch, memory isolation and scientific identity without integrating ALNA.
"""

import subprocess
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]


def test_comparison_memory_and_identity(tmp_path: Path) -> None:
    """
    Reuses matching results, isolates caller mutation and recomputes changed scientific identities.
    """

    harness = """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import xarray as xr
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
from rheology_figures import tidal_comparison as tidal
memory = {}
response = xr.Dataset({"value": ("sample", np.array([.3-.01j]))})
plan = SimpleNamespace(recipe_sha256="first", tasks=[SimpleNamespace(
    kind="rheology", task_id="comparison",
    profiles=SimpleNamespace(attenuation=SimpleNamespace(sha256="q-profile")))])
collection = SimpleNamespace(selection=lambda task: task)
with (
    patch.object(tidal, "read_recipe"),
    patch.object(tidal, "plan_study", return_value=plan),
    patch.object(tidal, "runtime_identity", return_value={"source": "first"}) as runtime,
    patch.object(tidal, "output_directory", return_value=Path(sys.argv[2])),
    patch.object(tidal, "prepare_study") as prepare,
    patch.object(tidal, "run_study", return_value=SimpleNamespace(state="completed")) as run,
    patch.object(tidal, "read_collection", return_value=collection),
    patch.object(tidal, "load_response", return_value=response),
):
    first = tidal.integrated_comparison(Path("recipe.json"), memory)
    first["value"].values[:] = 99
    second = tidal.integrated_comparison(Path("recipe.json"), memory)
    np.testing.assert_allclose(second["value"], [.3-.01j])
    assert prepare.call_count == run.call_count == 1
    assert second.attrs["comparison_identity"] in memory
    plan.recipe_sha256 = "changed-parameters"
    tidal.integrated_comparison(Path("recipe.json"), memory)
    assert run.call_count == 2
    runtime.return_value = {"source": "changed"}
    tidal.integrated_comparison(Path("recipe.json"), memory)
    assert run.call_count == 3
    run.return_value.state = "failed"
    runtime.return_value = {"source": "failed"}
    try:
        tidal.integrated_comparison(Path("recipe.json"), memory)
    except RuntimeError:
        pass
    else:
        raise AssertionError("An incomplete study must fail.")
    assert len(memory) == 3

import json

def produce(recipe, attempt):
    archive = attempt / "comparison.npz"
    values = np.ones((2, 3, 3))
    np.savez(archive, periods=np.array([.03, 100.]), real=values*.3, imag=values*-.01,
             partial_real=values*.4, partial_imag=values*-.02,
             elastic_real=values[:1]*.25, elastic_imag=values[:1]*0)
    return archive

with (
    patch.object(tidal, "output_directory", return_value=Path(sys.argv[2]) / "default"),
    patch.object(tidal, "compute_default_comparison", side_effect=produce) as compute,
):
    cached = {}
    result = tidal.default_comparison(cached)
    np.testing.assert_allclose(result.alpha_partial, .4-.02j)
    result.response.values[:] = 99
    restored = tidal.default_comparison(cached)
    np.testing.assert_allclose(restored.response, .3-.01j)
    restored = tidal.default_comparison({})
    assert compute.call_count == 1
    root = Path(restored.attrs["comparison_source"])
    completion = json.loads((root / "completion.json").read_text())
    (root / completion["archive"]).write_bytes(b"corrupt")
    try:
        tidal.default_comparison({})
    except ValueError as error:
        assert "checksum" in str(error)
    else:
        raise AssertionError("Damaged cached products must fail.")

from rheology_figures.responses import verify_comparison_q
source = Path(sys.argv[2]) / "source"
(source / "tasks").mkdir(parents=True)
for task, q_profile in (("reference", "prem-q"), ("envelope", "resovsky-q")):
    (source / "tasks" / f"{task}.json").write_text(json.dumps({
        "profiles": {"attenuation": {"sha256": q_profile}}
    }))
comparison = xr.Dataset(attrs={"comparison_q_profile_sha256": "prem-q"})
verify_comparison_q(comparison, ((source, "reference"), (source, "envelope")))
assert comparison.attrs["comparison_q_matched_tasks"] == "reference"
comparison.attrs["comparison_q_profile_sha256"] = "resovsky-q"
try:
    verify_comparison_q(comparison, ((source, "reference"), (source, "envelope")))
except ValueError:
    pass
else:
    raise AssertionError("Matching only the envelope must fail.")
"""
    result = subprocess.run(
        [
            str(WORKSPACE / "workspace_venv/bin/python"),
            "-c",
            harness,
            str(WORKSPACE),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
