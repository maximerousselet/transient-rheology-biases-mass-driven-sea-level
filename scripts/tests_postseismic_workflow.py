"""
Validates postseismic producer links and local inverse fits without ALNA integration.
"""

import subprocess
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
PYTHON = WORKSPACE / "workspace_venv" / "bin" / "python"


CONSTRAINT_SETUP = """
import hashlib as constraint_hashlib
import json as constraint_json
from pathlib import Path as ConstraintPath
from tempfile import TemporaryDirectory
from alna import tidal_constraints as constraint_module
constraint_directory = TemporaryDirectory()
constraint_root = ConstraintPath(constraint_directory.name)
constraint_rows = [dict(period_label=label, period_years=period,
    real=.31, imag=-.004, sigma_real=.005, sigma_imag=.003,
    attribution="Synthetic integrated constraint fixture")
    for label, period in (("Mf",13.66/365.25),("Mm",27.55/365.25),
                           ("Chandler",433.7/365.25))]
constraint_rows.append(dict(period_label="18.6-year",period_years=18.6,
    real=.335,imag=-.024,sigma_real=.030,sigma_imag=.008,attribution="Direct paper"))
constraint_path = constraint_root / "fit_constraints.json"
constraint_path.write_text(constraint_json.dumps(dict(constraints=constraint_rows,
    elastic_k2=.2983,sensitivity=-.0006,provenance="provenance.json")))
(constraint_root / "provenance.json").write_text('{"source_sha256": {}}')
(constraint_root / "latest.json").write_text(constraint_json.dumps(dict(
    file="fit_constraints.json",
    sha256=constraint_hashlib.sha256(constraint_path.read_bytes()).hexdigest(),
    provenance_sha256=constraint_hashlib.sha256((constraint_root / "provenance.json").read_bytes()).hexdigest())))
constraint_module.constraint_root = lambda: constraint_root
"""


@pytest.mark.parametrize("reference", [0.08, 0.15, 0.29])
def test_tidal_local_fit_reference_and_uncertainty(tmp_path: Path, reference: float) -> None:
    """
    Recovers known shifts from several recorded alpha references and propagates known errors.
    """

    harness = """
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
import fit_tidal_mantle_alpha as fit
reference = float(sys.argv[2])
observations = fit.constraints()
assert observations[0].real == .31 and observations[-1].real == .335
samples = []
information = 0.0
for index, observation in enumerate(observations, 1):
    real_slope, imag_slope = index / 10, -index / 20
    information += (real_slope / observation.sigma_real)**2
    information += (imag_slope / observation.sigma_imag)**2
    samples.append(fit.Sample(
        attenuation="PREM", endpoint="min", alpha_asth=.11, Delta_asth=5,
        alpha_non_asth=reference, period_label=observation.period_label,
        period_years=observation.period_years,
        k2_real=observation.real-.04*real_slope,
        k2_imag=observation.imag-.04*imag_slope,
        dk2_dalpha_non_asth_real=real_slope, dk2_dalpha_non_asth_imag=imag_slope,
    ))
result, residuals = fit.fit_case(samples, observations)
np.testing.assert_allclose(result["alpha_non_asth_fit"], reference+.04)
np.testing.assert_allclose(result["sigma_alpha"], 1/np.sqrt(information))
assert result["alpha_reference"] == reference
assert result["degrees_of_freedom"] == 7 and len(residuals) == 8
assert result["chi_squared"] < 1e-20
scaled = [replace(item, sigma_real=2*item.sigma_real, sigma_imag=2*item.sigma_imag)
          for item in observations]
second, _ = fit.fit_case(samples, scaled)
np.testing.assert_allclose(second["alpha_non_asth_fit"], result["alpha_non_asth_fit"])
np.testing.assert_allclose(second["sigma_alpha"], 2*result["sigma_alpha"])
zero = [item.model_copy(update={"dk2_dalpha_non_asth_real": 0.,
                               "dk2_dalpha_non_asth_imag": 0.}) for item in samples]
try:
    fit.fit_case(zero, observations)
except ValueError as error:
    assert "identifiable" in str(error)
else:
    raise AssertionError("Zero sensitivity must fail.")
"""
    result = subprocess.run(
        [str(PYTHON), "-c", CONSTRAINT_SETUP + harness, str(WORKSPACE), str(reference)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_postseismic_discovery_and_producer_links(tmp_path: Path) -> None:
    """
    Follows successful publications, rejects stale and damaged inputs, and maps changed alpha.
    """

    harness = r"""
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
import fit_post_seismic as producer
import post_seismic_tidal_end_members as launcher
import fit_tidal_mantle_alpha as fit
root = Path(sys.argv[2])
alpha = root / "alpha.csv"
alpha.write_text("attenuation_profile,viscosity_profile,model,alpha,Q_mu,Delta,"
                 "depth_top_km,depth_bottom_km\n"
                 "PREM,VM7,B3,.11,80,3.4,100,220\n"
                 "PREM,VM7,B2,.17,143,15,220,300\n"
                 "Resovsky,VM7,B3,.09,62,3.4,100,220\n"
                 "Resovsky,VM7,B2,.18,168,15,220,300\n")
assert launcher.default_alpha_output() == producer.default_alpha_output()
cases = launcher.select_cases(alpha, "VM7")
inventory = root / "runs"
for name, reference in (("first", .15), ("second", .27)):
    run = inventory / name
    run.mkdir(parents=True)
    settings = launcher.Settings("VM7", reference, 1, 3e19, True)
    plan = launcher.make_plan(alpha, cases, settings)
    (run / "plan.json").write_text(plan)
    assert json.loads(plan)["mantle_upper_time_seconds"] == 3155760000000.0
    records = []
    for case in cases:
        for label, period in launcher.PERIODS.items():
            records.append(dict(
                attenuation=case.attenuation, endpoint=case.endpoint,
                alpha_asth=case.alpha, Delta_asth=case.delta, alpha_non_asth=reference,
                period_label=label, period_years=period, k2_real=.31, k2_imag=-.01,
                dk2_dalpha_non_asth_real=.1, dk2_dalpha_non_asth_imag=-.02,
            ))
    with (run / "k2.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with patch.object(launcher, "default_run_root", return_value=inventory):
        launcher.publish_current_run(run)
assert fit.discover_run(alpha, None, inventory).name == "second"
plan, samples = fit.read_run(inventory / "second", alpha)
assert plan.settings.mantle_alpha == .27
assert all(sample.alpha_non_asth == .27 for sample in samples)
fit.publish(root / "inverse", inventory / "second", alpha, samples, fit.constraints())
with (root / "inverse/alpha_fits.csv").open() as stream:
    fitted = list(csv.DictReader(stream))
with (root / "inverse/constraint_residuals.csv").open() as stream:
    residuals = list(csv.DictReader(stream))
assert len(fitted) == 12 and len(residuals) == 96
assert all(float(row["alpha_reference"]) == .27 for row in fitted)
assert (root / "inverse/provenance.json").exists()
fit_metadata = json.loads((root / "inverse/provenance.json").read_text())
assert str(constraint_path.resolve()) in fit_metadata["input_sha256"]
old_identity = fit.default_fit_output(inventory / "second", alpha, "____")
saved_constraints = constraint_path.read_text()
changed_constraints = json.loads(saved_constraints)
changed_constraints["constraints"][0]["real"] = .32
constraint_path.write_text(json.dumps(changed_constraints))
pointer_path = constraint_root / "latest.json"
pointer = json.loads(pointer_path.read_text())
pointer["sha256"] = constraint_hashlib.sha256(constraint_path.read_bytes()).hexdigest()
pointer_path.write_text(json.dumps(pointer))
assert fit.constraints()[0].real == .32
assert fit.default_fit_output(inventory / "second", alpha, "____") != old_identity
constraint_path.write_text(saved_constraints)
pointer["sha256"] = constraint_hashlib.sha256(constraint_path.read_bytes()).hexdigest()
pointer_path.write_text(json.dumps(pointer))

assert [row.period_label for row in fit.selected_constraints("x_x_")] == ["Mm", "18.6-year"]
assert [row.period_label for row in fit.selected_constraints("____")] == [
    "Mf", "Mm", "Chandler", "18.6-year"]
for mask in ("", "xxx", "xxxx", "_____", "__q_"):
    try:
        fit.selected_constraints(mask)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Invalid mask accepted: {mask}")
with patch.object(sys, "argv", ["fit_tidal", "--alpha-input", str(alpha),
     "--alna-run", str(inventory / "second"), "--mode-mask", "x_x_",
     "--run", "--output", str(root / "masked")]):
    fit.main()
with (root / "masked/alpha_fits.csv").open() as stream:
    masked_fits = list(csv.DictReader(stream))
with (root / "masked/constraint_residuals.csv").open() as stream:
    masked_residuals = list(csv.DictReader(stream))
assert len(masked_fits) == 12 and len(masked_residuals) == 48
assert {row["period_label"] for row in masked_residuals} == {"Mm", "18.6-year"}
assert all(int(row["degrees_of_freedom"]) == 3 for row in masked_fits)
assert all(float(narrow["sigma_alpha"]) > float(full["sigma_alpha"])
           for narrow, full in zip(masked_fits, fitted))
for mask, label in (("_xxx", "Mf"), ("x_xx", "Mm"), ("xx_x", "Chandler"),
                    ("xxx_", "18.6-year")):
    assert [item.period_label for item in fit.selected_constraints(mask)] == [label]
metadata = json.loads((root / "masked/provenance.json").read_text())
assert metadata["mode_mask"] == "x_x_"
assert metadata["mode_order"] == ["Mf", "Mm", "Chandler", "18.6-year"]
from contextlib import redirect_stdout
from io import StringIO
outputs = []
for mask in ("____", "x_x_"):
    preview = StringIO()
    with redirect_stdout(preview), patch.object(sys, "argv", ["fit_tidal",
         "--alpha-input", str(alpha), "--alna-run", str(inventory / "second"),
         "--mode-mask", mask]):
        fit.main()
    outputs.append(next(line for line in preview.getvalue().splitlines() if line.startswith("Output:")))
assert outputs[0] != outputs[1]

(inventory / "latest.json").unlink()
try:
    fit.discover_run(alpha, None, inventory)
except ValueError as error:
    assert "found 2" in str(error)
else:
    raise AssertionError("Ambiguous legacy runs must fail.")
assert fit.discover_run(alpha, inventory / "first").name == "first"
plan_path = inventory / "first/plan.json"
saved_plan = plan_path.read_text()
old_plan = json.loads(saved_plan)
old_plan["mantle_upper_time_seconds"] = 0
plan_path.write_text(json.dumps(old_plan))
try:
    fit.read_run(inventory / "first", alpha)
except ValueError as error:
    assert "prescribed mantle upper time" in str(error)
else:
    raise AssertionError("Unbounded legacy rheology must fail.")
plan_path.write_text(saved_plan)
alpha.write_text(alpha.read_text()+"\n")
try:
    fit.read_run(inventory / "second", alpha)
except ValueError as error:
    assert "current postseismic" in str(error)
else:
    raise AssertionError("Changed upstream bytes must fail.")
alpha.write_text(alpha.read_text().rstrip()+"\n")
manifest = {"sources_sha256": {}, "products_sha256": {"alpha.csv": "incorrect"}}
(root / "provenance.json").write_text(json.dumps(manifest))
try:
    launcher.select_cases(alpha, "VM7")
except ValueError as error:
    assert "producer provenance" in str(error)
else:
    raise AssertionError("Corrupt producer output must fail.")
with patch.object(sys, "argv", ["fit_post_seismic", "--fit-years", "2", "25"]), \
     patch.object(producer, "export_results") as export:
    producer.main()
assert export.call_args.args[0].fit_years == [2., 25.]
def fake_fit(model, quality, window):
    assert window == (2., 25.)
    return dict(model=model.name, Q_mu=quality, alpha=.12, Delta=sum(model.ratios))
settings = Namespace(data_output=root / "producer", figure_output=root / "figures",
                     fit_years=[2.,25.], replace=False, legacy_layer_fits=True, attenuation=["PREM"], viscosity=["VM7"])
intervals = producer.intersect_profiles("VM7", "PREM")
with patch.object(producer, "fit_model", side_effect=fake_fit) as model_fit, \
     patch.object(producer, "plot_results") as plot:
    producer.export_results(settings, intervals)
assert model_fit.call_count == 12
assert plot.call_args.args[-1] == (2.,25.)
metadata = json.loads((settings.data_output / "provenance.json").read_text())
assert metadata["fit_years"] == [2.,25.]
import numpy as np
for profile, expected_quality in (("PREM",80), ("Resovsky",62)):
    selected = producer.softest_intervals("VM7", profile)
    assert len(selected) == 1
    assert (selected[0].depth_top_km, selected[0].depth_bottom_km) == (80.,220.)
    assert selected[0].q_mu == expected_quality
    local = producer.thickness_scaled_model(producer.MODELS[0], .7)
    time = np.geomspace(.01, 1000, 101) * producer.YEAR
    np.testing.assert_allclose(.7 * (producer.burgers_creep(time, local) - 1),
                               producer.burgers_creep(time, producer.MODELS[0]) - 1)
    actual = producer.fit_model(local, expected_quality)
    expected_alpha = .129642952 if profile == "PREM" else .111588599
    np.testing.assert_allclose(actual["alpha"], expected_alpha, atol=1e-7, rtol=0)
assert producer.MODELS[-1].ratios == (1 / 3.9, 5.0)
corrected_alpha = root / "corrected/alpha.csv"
corrected_alpha.parent.mkdir()
corrected_alpha.write_text(
    "attenuation_profile,viscosity_profile,model,alpha,Q_mu,Delta,depth_top_km,"
    "depth_bottom_km,thickness_scale,layer_selection\n"
    "PREM,VM7,Reference,.129642952,80,7.142857142857143,80,220,.7,full_softest_q_layer\n"
    "Resovsky,VM7,Reference,.111588599,62,7.142857142857143,80,220,.7,full_softest_q_layer\n"
    "PREM,VM7,Two-Kelvin-Voigt reference,.151504424,80,7.50915750915751,80,220,.7,full_softest_q_layer\n"
    "Resovsky,VM7,Two-Kelvin-Voigt reference,.132209633,62,7.50915750915751,80,220,.7,full_softest_q_layer\n"
)
corrected_cases = launcher.select_cases(corrected_alpha, "VM7")
assert len(corrected_cases) == 16
assert {case.delta for case in corrected_cases if case.endpoint in ("min", "max")} == {
    value / .7 for value in launcher.DELTAS}
for profile in ("PREM", "Resovsky"):
    references = {case.endpoint: case for case in corrected_cases if case.attenuation == profile
                  and case.endpoint.startswith("reference_")}
    assert set(references) == {"reference_boulze", "reference_klein"}
    assert references["reference_boulze"].delta == 5 / .7
    np.testing.assert_allclose(references["reference_klein"].delta, (5 + 1/3.9) / .7)
    assert len(references["reference_klein"].sources) == 1
with patch.object(launcher, "SolidEarthParameters", side_effect=RuntimeError("geometry checked")):
    transient = launcher.load_profile("unif_asth_non_asth", "transient")
    original_load = launcher.load_profile
    def capture_transient(name, component):
        return transient if component == "transient" else original_load(name, component)
    with patch.object(launcher, "load_profile", side_effect=capture_transient):
        try:
            launcher.build_model(corrected_cases[0], launcher.Settings("VM7",.15,1,3e19,True))
        except RuntimeError as error:
            assert str(error) == "geometry checked"
np.testing.assert_allclose(transient.r_limits[1:3], [6151000.,6291000.])
np.testing.assert_allclose(transient.polynomials[r"\Delta"][1], [3.4 / .7])


producer.verify_alpha_output(settings.data_output / "alpha.csv")
"""
    result = subprocess.run(
        [str(PYTHON), "-c", CONSTRAINT_SETUP + harness, str(WORKSPACE), str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mask", ["xxx", "xxxxx", "xxxx", "__q_"])
def test_tidal_rejects_invalid_mode_mask(mask: str, tmp_path: Path) -> None:
    """
    Rejects invalid masks through the real CLI before consulting upstream inputs.
    """

    result = subprocess.run(
        [
            str(PYTHON),
            str(WORKSPACE / "python_scripts/fit_tidal_mantle_alpha.py"),
            "--mode-mask",
            mask,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert "Mode mask must" in result.stderr


def test_postseismic_pipeline_cache_and_cleanup(tmp_path: Path) -> None:
    """
    Rejects changed scientific inputs and corrupt fits while retaining only owned output products.
    """

    harness = r"""
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
import run_postseismic_fits as pipeline
import post_seismic_tidal_end_members as tidal
import fit_tidal_mantle_alpha as inverse
root = Path(sys.argv[2])
alpha = root / "alpha.csv"
alpha.write_text("attenuation_profile,viscosity_profile,model,alpha,Q_mu,Delta,"
                 "depth_top_km,depth_bottom_km\n"
                 "PREM,VM7,B3,.12,80,3.4,80,220\n"
                 "Resovsky,VM7,B3,.10,62,3.4,80,220\n")
provenance = root / "provenance.json"
provenance.write_text(json.dumps({"sources_sha256": {}, "products_sha256": {}}))
settings = tidal.Settings("VM7", .15, 1, 3e19, True)
cases = tidal.select_cases(alpha, "VM7")
source = root / "tidal" / "0123456789abcdef"
source.mkdir(parents=True)
(source / "plan.json").write_text(tidal.make_plan(alpha, cases, settings))
(source / "k2.csv").write_text("retained tidal data\n")
with patch.object(inverse, "discover_run", return_value=source):
    assert pipeline.compatible_tidal_run(alpha, replace(settings, workers=12)) == source
    provenance.write_text(json.dumps({"sources_sha256": {}, "products_sha256": {},
                                     "metadata_only": True}))
    assert pipeline.compatible_tidal_run(alpha, settings) == source
    assert pipeline.compatible_tidal_run(alpha, replace(settings, mantle_alpha=.2)) is None
    original = alpha.read_text()
    alpha.write_text(original.replace(".12", ".13"))
    assert pipeline.compatible_tidal_run(alpha, settings) is None
    alpha.write_text(original)
result = root / "inverse" / "0123456789abcdef"
result.mkdir(parents=True)
for name in ("alpha_fits.csv", "constraint_residuals.csv"):
    (result / name).write_text("current result\n")
metadata = {
    "input_sha256": {str(path.resolve()): inverse.file_hash(path)
                     for path in inverse.input_files(source, alpha)},
    "mode_mask": "__x_",
    "products_sha256": {name: inverse.file_hash(result / name)
                        for name in ("alpha_fits.csv", "constraint_residuals.csv")},
}
(result / "provenance.json").write_text(json.dumps(metadata))
pipeline.verify_inverse(result, source, alpha, "__x_")
(result / "alpha_fits.csv").write_text("damaged result\n")
try:
    pipeline.verify_inverse(result, source, alpha, "__x_")
except ValueError as error:
    assert "checksum mismatch" in str(error)
else:
    raise AssertionError("Corrupt inverse output must fail.")
for current in (source, result):
    (current.parent / "fedcba9876543210").mkdir()
    (current.parent / "unrelated").mkdir()
for case in cases:
    (source / case.name).mkdir()
pipeline.prune_outputs(source, result)
for current in (source, result):
    assert current.exists() and (current.parent / "unrelated").exists()
    assert not (current.parent / "fedcba9876543210").exists()
assert (source / "k2.csv").exists() and (source / "plan.json").exists()
assert all(not (source / case.name).exists() for case in cases)
"""
    result = subprocess.run(
        [str(PYTHON), "-c", CONSTRAINT_SETUP + harness, str(WORKSPACE), str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_study_alpha_bounds_and_document_updates(tmp_path: Path) -> None:
    """
    Uses one-sigma mantle bounds, decimal rounding and repeatable configuration/doc updates.
    """

    harness = """
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]) / "python_scripts"))
import update_study_alphas as update
root = Path(sys.argv[2])
(root / "provenance.json").write_text(json.dumps({"mode_mask": "__x_"}))
rows = [
    {"attenuation": "PREM", "endpoint": "reference_boulze",
     "alpha_non_asth_fit": ".131", "alpha_minus_1sigma": ".116",
     "alpha_plus_1sigma": ".146"},
    {"attenuation": "Resovsky", "endpoint": "max",
     "alpha_non_asth_fit": ".133", "alpha_minus_1sigma": ".111",
     "alpha_plus_1sigma": ".154"},
]
with (root / "alpha_fits.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
cases = [SimpleNamespace(attenuation="PREM", endpoint="reference_boulze", alpha=.125),
         SimpleNamespace(attenuation="Resovsky", endpoint="min", alpha=.104),
         SimpleNamespace(attenuation="Resovsky", endpoint="max", alpha=.151)]
with patch.object(update.inverse, "discover_run", return_value=root), \\
     patch.object(update, "verify_inverse"), \\
     patch.object(update.tidal, "select_cases", return_value=cases):
    values = update.derive_alphas(root / "alpha.csv", root, "boulze")
assert values == {"asthenosphere": ("0.10", "0.15", "0.13"),
                  "mantle": ("0.11", "0.15", "0.13")}
workspace = Path(sys.argv[1])
changes = update.updates(workspace, values)
assert "MANTLE_ALPHAS = (0.11, 0.15)" in changes[workspace / "alna/alna/load_study_design.py"]
assert 'data-study="Intermediate">0.11, 0.15' in changes[workspace / "load_models/docs/PIPELINE_PARAMETERS.html"]
assert update.rounded(.145) == "0.15"
for path, content in changes.items():
    target = root / path.relative_to(workspace)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
assert list(update.updates(root, values).values()) == list(changes.values())
values["mantle"] = ("0.13", "0.13", "0.13")
assert "MANTLE_ALPHAS = (0.13,)" in update.source_update(root / "alna/alna/load_study_design.py", values)
"""
    result = subprocess.run(
        [str(PYTHON), "-c", CONSTRAINT_SETUP + harness, str(WORKSPACE), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
