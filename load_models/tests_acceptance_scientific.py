"""
Checks real-input adapters and reports disk leakage errors without an absolute accuracy target.
"""

import hashlib
import importlib
import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from tests_pipeline import compact_case, compact_final_trend

from alna.parameters import ComponentParameters, SolidEarthParameters
from alna.solid_earth_model import SolidEarthModelDescription
from load_models.acceptance import (
    coastal_leakage_diagnostic,
    coastal_load,
    grid_diagnostic,
)
from load_models.contracts import (
    BatchPolicy,
    CompactRunSpec,
    EwhReference,
    HarmonicConvention,
    HistoryPolicy,
    InputProvenance,
    LoveNumberResponse,
    ReconstructionSettings,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    StageDiagnostics,
    StageResult,
    TimePolicy,
)
from load_models.degree_one import invert_degree_one
from load_models.elastic_preparation import prepare_elastic_selection
from load_models.harmonics import select_ocean, synthesise_grid
from load_models.histories import prepare_history, prepare_pole_history
from load_models.history_time import (
    SECONDS_PER_YEAR,
    build_time_axis,
    product_time_policy,
)
from load_models.inputs import (
    bundled_sources,
    load_inputs,
    read_history,
    read_pole,
    verify_source,
)
from load_models.jobs import (
    THREAD_ENVIRONMENT,
    execute_pipeline,
    worker_command,
    write_manifest,
)
from load_models.leakage import load_ddk_kernel
from load_models.love_numbers import interpolate_response, load_response
from load_models.pipeline import run_compact_pipeline
from load_models.pole_preparation import (
    IERS_POLE_MODEL,
    conventional_pole_tide,
    extend_c01,
)
from load_models.products import digest_file, read_result, result_directory
from load_models.responses import PreparedResponse, prepare_response
from load_models.study_preparation import (
    prepare_product,
    read_ewh_reference,
    selected_reference,
)
from load_models.study_recipe import read_recipe
from load_models.workflow_inputs import (
    SourceLocations,
    prepare_template,
    selected_inventory,
)
from symbolic_base_models import load_base_model, output_directory

PRODUCTS = [
    "CSR_DDK5.nc",
    "GFZ_DDK5.nc",
    "JPL_DDK5.nc",
    "ITSG_DDK5.nc",
    pytest.param("ENSEMBLE_MSSA.nc", marks=pytest.mark.mssa),
]


def selected_export(name: str) -> InputProvenance:
    """
    Rechecks a dated native export identity without treating the audit as a worker manifest.
    """

    inventory = json.loads(
        selected_inventory(
            output_directory("pygfotoolbox") / "GRACE(-FO)", branches=("ddk5",)
        ).read_text(encoding="utf-8")
    )
    candidates = [
        record
        for run in inventory["grace_runs"][:2]
        for record in run["files"]
        if Path(record["path"]).name == name
    ]
    assert len(candidates) == 1, f"Missing unique native export: {name}."
    record = candidates[0]
    source = InputProvenance(
        output_directory("pygfotoolbox")
        / "GRACE(-FO)"
        / Path(record["path"]).relative_to(Path(inventory["root"]) / "GRACE(-FO)"),
        record["sha256"],
        record["bytes"],
        "contemporary",
        "audit",
        (),
    )
    verify_source(source)

    return source


def benchmark_harmonic_limit() -> int:
    """
    Requires the actual selected export producers to report one common maximum input degree.
    """

    inventory = json.loads(
        selected_inventory(
            output_directory("pygfotoolbox") / "GRACE(-FO)", branches=("ddk5",)
        ).read_text(encoding="utf-8")
    )
    degrees = set()

    for run in inventory["grace_runs"][:2]:

        if os.environ.get("WORKSPACE_GRACE_STAGE") == "ddk5" and run.get("branch") != "ddk5":

            continue
        record = next(
            item for item in run["sidecars"] if Path(item["path"]).name == "coverage.json"
        )
        path = Path(record["path"])
        verify_source(
            InputProvenance(path, record["sha256"], record["bytes"], "coverage", "producer", ())
        )
        coverage = json.loads(path.read_text(encoding="utf-8"))
        degrees.update(int(coverage[centre]["degree"]) for centre in ("CSR", "GFZ", "JPL", "ITSG"))

    assert (
        len(degrees) == 1
    ), "Selected products require an explicit common-degree comparison policy."

    return degrees.pop()


@pytest.mark.parametrize("name", PRODUCTS)
def test_one_degree_observation_diagnostic(name: str) -> None:
    """
    Verifies retained dates, flags, finite trends and coordinate rank for all five actual exports.
    """

    source = selected_export(name)

    with xr.open_dataset(source.path) as dataset:

        result = grid_diagnostic(dataset, harmonic_limit=benchmark_harmonic_limit())

    expected = {
        "CSR_DDK5.nc": 193,
        "GFZ_DDK5.nc": 194,
        "JPL_DDK5.nc": 188,
        "ITSG_DDK5.nc": 200,
    }
    assert result.sizes == {
        "time": expected.get(name, 240),
        "lat": 180,
        "lon": 360,
        "cs": 2,
        "degree": benchmark_harmonic_limit() + 1,
        "order": benchmark_harmonic_limit() + 1,
    }
    assert result.attrs["projection_rank"] == (benchmark_harmonic_limit() + 1) ** 2
    assert np.isfinite(result.trend.values).all()
    assert result.interpolated.dims == ("time",)
    assert result.interpolated.dtype == bool

    if name == "ENSEMBLE_MSSA.nc":

        np.testing.assert_array_equal(
            result.time.values.astype("datetime64[M]"),
            np.arange("2003-01", "2023-01", dtype="datetime64[M]"),
        )

    print(
        name,
        source.sha256,
        result.attrs,
        "interpolated_epochs",
        int(result.interpolated.sum()),
    )


def test_approved_conventional_pole_preparation() -> None:
    """
    Builds the declared IERS correction from the unchanged C01 snapshot and approved continuation.
    """

    source = next(item for item in bundled_sources() if item.role == "pole_c01")
    pole = read_pole(source)
    extended = extend_c01(pole)
    assert float(extended.pole_epoch[-1]) == 2023
    assert extended.attrs["pole_last_observed_year"] == 2020
    dates = xr.DataArray(
        np.array(["2003-01-15", "2022-12-15"], dtype="datetime64[s]"),
        dims="observation",
    )
    axis = build_time_axis(TimePolicy(SECONDS_PER_YEAR / 12), dates)
    prepared = conventional_pole_tide(prepare_pole_history(pole, axis), IERS_POLE_MODEL)
    assert np.isfinite(prepared.conventional_c21).all()
    assert np.isfinite(prepared.conventional_s21).all()
    assert prepared.attrs["correction_action"] == "removed_from_input"
    print("approved conventional pole preparation", prepared.attrs)


def elastic_reference(tmp_path: Path) -> tuple[EwhReference, LoveNumberResponse]:
    """
    Integrates a fresh PREM elastic reference from workspace profiles and freezes its period table.
    """

    workspace = Path(__file__).resolve().parents[1]
    parameters = load_base_model(
        name="parameters", path=workspace / "alna", base_model_type=SolidEarthParameters
    )
    parameters.model.component_parameters = ComponentParameters()
    parameters.compute_partials = False
    model = SolidEarthModelDescription(
        name="PREM",
        path=workspace / "alna/solid_earth_model_profile_descriptions/elastic",
    ).generate_solid_earth_numerical_model(name="PREM", solid_earth_parameters=parameters)
    model.compute_love_numbers(
        period_tab_per_degree={degree: np.array([1.0]) for degree in range(1, 97)},
        path=tmp_path,
        format_name=False,
    )
    model_path = tmp_path / "PREM.json"
    source = InputProvenance(
        model_path,
        hashlib.sha256(model_path.read_bytes()).hexdigest(),
        model_path.stat().st_size,
        "elastic_model",
        "Fresh ALNA elastic integration from workspace profiles",
        (),
    )
    verify_source(source)
    evidence = "; ".join(
        f"{name}:sha256={hashlib.sha256((workspace / name).read_bytes()).hexdigest()}"
        for name in (
            "alna/parameters.json",
            "alna/alna/constants.py",
            "alna/alna/solid_earth_model.py",
        )
    )
    selection = prepare_elastic_selection(source, tmp_path / "elastic_periods.json", evidence)
    frequency = xr.DataArray(
        [1 / (3 * SECONDS_PER_YEAR)],
        dims="frequency",
        coords={"frequency": [1 / (3 * SECONDS_PER_YEAR)]},
        attrs={"units": "Hz"},
    )
    degrees = xr.DataArray(np.arange(1, benchmark_harmonic_limit() + 1), dims="degree")
    response = interpolate_response(load_response(selection), selection, frequency, degrees)
    potential = response.elastic_values.sel(boundary="load", component="k", drop=True)
    print("elastic association", evidence, "model", source.sha256)

    return (
        EwhReference(potential, 6371000, 5514, 1000, source, selection.reference_frame),
        response,
    )


@pytest.mark.parametrize("level", [5, 7])
def test_disk_leakage_diagnostics(level: int, tmp_path: Path) -> None:
    """
    Verifies finite, consistent disk diagnostics with actual DDK kernels and ALNA references.
    """

    filter_ddk = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")

    path = Path(filter_ddk.apply_ddk_filter_dir) / f"DDK{level}.ddk"
    source = InputProvenance(
        path,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        path.stat().st_size,
        "DDK",
        "pinned resource",
        (),
    )
    kernel = load_ddk_kernel(source, level)
    reference, unused_response = elastic_reference(tmp_path)
    result = coastal_leakage_diagnostic(kernel, reference, 1, benchmark_harmonic_limit(), 1)
    assert result.stage.values.tolist() == [
        "unfiltered_truncated",
        "observed",
        "corrected",
    ]
    assert np.isfinite(result.to_array().values).all()
    assert result.attrs["ddk_sha256"] == source.sha256
    assert result.attrs["ddk_level"] == level
    assert 0 < float(result.selected_ocean_fraction) <= 1

    for name in (
        "ocean_mean_error",
        "ocean_rms_error",
        "ocean_mean_error_vs_unfiltered",
    ):

        assert result[name].attrs["units"] == "mm yr-1"

    np.testing.assert_allclose(
        result.ocean_mean_error_vs_unfiltered,
        result.ocean_mean_error
        - result.ocean_mean_error.sel(stage="unfiltered_truncated", drop=True),
        rtol=0,
        atol=1e-14,
    )
    print(f"DDK{level}, native-grid disk; descriptive errors", result.to_dict())


def test_native_degree_elastic_inversion(tmp_path: Path) -> None:
    """
    Composes the actual serial inversion with real ALNA responses on one-degree quadrature.
    """

    reference, response = elastic_reference(tmp_path)
    source, area, ocean = coastal_load(reference, 1, benchmark_harmonic_limit(), 1)
    settings = ReconstructionSettings(
        HistoryPolicy("mean", None, None, 0),
        TimePolicy(SECONDS_PER_YEAR),
        SpatialPolicy(
            benchmark_harmonic_limit(),
            tuple(area.lat.values),
            tuple(area.lon.values),
            1e-10,
        ),
    )
    spec = RunSpec(
        "elastic-inversion-diagnostic",
        "trend",
        RunInputs(
            (),
            response.selection,
            reference,
            reference,
            IERS_POLE_MODEL,
            "upstream ocean correction retained",
        ),
        HarmonicConvention(reference.reference_frame),
        settings,
    )
    spectrum = xr.DataArray(
        np.concatenate((np.zeros_like(source.values), source.values, source.values)).astype(
            complex
        ),
        dims=("frequency", "cs", "degree", "order"),
        coords={
            "frequency": np.fft.fftfreq(3, SECONDS_PER_YEAR),
            "cs": source.cs,
            "degree": source.degree,
            "order": source.order,
        },
        attrs={"units": "mm"},
    )
    spectrum.frequency.attrs["units"] = "Hz"
    selection = select_ocean(xr.zeros_like(area).assign_attrs(units="mm yr-1"), ocean, area)
    stage = StageResult(
        "reestimation",
        spectrum,
        StageDiagnostics(xr.Dataset(), xr.Dataset(), xr.Dataset()),
        spec.convention,
        reference,
        (),
    )
    result = invert_degree_one(
        stage,
        response,
        selection.rename(leakage_selection="degree_one_selection"),
        spec,
    )
    assert int(result.diagnostics.values["rank"].isel(frequency=1)) == 4
    np.testing.assert_array_equal(result.coefficients.values[:, :, 2:], spectrum.values[:, :, 2:])
    np.testing.assert_array_equal(
        result.coefficients.values[1], result.coefficients.values[2].conj()
    )
    assert np.isfinite(result.diagnostics.auxiliary.geoid.values).all()
    print("degree96 elastic disk inversion", result.diagnostics.values.to_dict())


def file_route_spec(directory: Path, elastic: bool) -> RunSpec:
    """
    Pins synthetic coarse observations and ALNA bytes with bundled history/C01 and real DDK5.
    """

    spec, inputs, unused_response, unused_kernel = compact_case(directory, elastic=elastic)
    contemporary = xr.Dataset(
        {
            "ewh": synthesise_grid(
                inputs.contemporary_coefficients.rename(observation="time"),
                inputs.lat,
                inputs.lon,
                spec.convention,
            ),
            "interpolated": inputs.interpolated.rename(observation="time").astype(np.int8),
        },
        attrs={"contemporary_product": "ddk5"},
    )
    contemporary.to_netcdf(directory / "observations.nc")
    masks = inputs[
        ["ocean", "cell_area_m2", "m1", "m2", "conventional_c21", "conventional_s21"]
    ].copy()
    masks["ocean"] = masks.ocean.astype(np.int8)
    masks.to_netcdf(directory / "masks.nc")
    module = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")
    kernel = Path(module.apply_ddk_filter_dir) / "DDK5.ddk"
    sources = list(bundled_sources())

    for path, role in (
        (directory / "observations.nc", "contemporary"),
        (directory / "masks.nc", "spatial_masks"),
        (kernel, "ddk_kernel"),
    ):

        sources.append(
            InputProvenance(
                path.resolve(),
                digest_file(path),
                path.stat().st_size,
                role,
                "Agent 6 coarse file route; pinned DDK5 resource.",
                (),
            )
        )

    reference = replace(
        spec.inputs.input_ewh_reference,
        provenance=spec.inputs.response.elastic_reference.model,
    )
    return replace(
        spec,
        inputs=replace(
            spec.inputs,
            sources=tuple(sources),
            input_ewh_reference=reference,
            selected_ewh_reference=reference,
        ),
    )


@pytest.mark.parametrize("elastic", [True, False])
def test_fresh_compact_cli_file_route(tmp_path: Path, elastic: bool) -> None:
    """
    Calculates through actual adapters in a subprocess, verifies exact reload, then resumes.
    """

    spec = file_route_spec(tmp_path, elastic)
    root = tmp_path / "fresh-results"
    manifest = write_manifest((spec,), tmp_path / "manifest")
    batches = BatchPolicy(4, 31, 17)
    measurement = tmp_path / "worker-resource.txt"
    started = time.perf_counter()
    completed = subprocess.run(
        [
            "/usr/bin/time",
            "-f",
            "%M",
            "-o",
            str(measurement),
            *worker_command(manifest, root, 1, batches),
        ],
        env={**os.environ, **THREAD_ENVIRONMENT},
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    path = result_directory(CompactRunSpec(spec), root)
    loaded = read_result(path, CompactRunSpec(spec))
    assert loaded.normalization.converged
    assert loaded.execution == batches
    assert loaded.payload.diagnostics.attrs["load_ratio_applications"] == 1
    expected = execute_pipeline(spec, batches)
    xr.testing.assert_identical(loaded.payload.fields, expected.payload.fields)
    xr.testing.assert_identical(loaded.payload.observations, expected.payload.observations)
    xr.testing.assert_identical(loaded.payload.constraints, expected.payload.constraints)
    before = {item.name: item.stat().st_mtime_ns for item in path.rglob("*") if item.is_file()}
    resumed = subprocess.run(
        worker_command(manifest, root, 1, BatchPolicy(9, 73, 29)),
        env={**os.environ, **THREAD_ENVIRONMENT},
        text=True,
        capture_output=True,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert before == {
        item.name: item.stat().st_mtime_ns for item in path.rglob("*") if item.is_file()
    }
    size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    print(
        {
            "elastic": elastic,
            "N": loaded.geometry.sample_count,
            "degree": 2,
            "dates": len(loaded.sampling.dates),
            "points": loaded.payload.fields.sizes["point"],
            "peak_worker_KiB": int(measurement.read_text()),
            "artifact_bytes": size,
            "elapsed_including_reload_and_resume_seconds": time.perf_counter() - started,
            "batches": batches,
        }
    )


def real_invariance_spec(tmp_path: Path, response: LoveNumberResponse) -> RunSpec:
    """
    Regenerates native geographic inputs with the explicitly selected fresh elastic reference.
    """

    workspace = Path(__file__).resolve().parents[1]
    module = importlib.import_module("pyGFOToolbox.processing.filter.filter_ddk")
    template = prepare_template(
        tmp_path / "source-inputs",
        SourceLocations(
            selected_inventory(output_directory("pygfotoolbox") / "GRACE(-FO)", branches=("ddk5",)),
            output_directory("pygfotoolbox") / "GRACE(-FO)",
            Path(module.apply_ddk_filter_dir),
            workspace / "load_models/examples/coarse_study.json",
            ("CSR_DDK5.nc", "GFZ_DDK5.nc", "JPL_DDK5.nc", "ITSG_DDK5.nc"),
        ),
        native=True,
    )
    recipe = read_recipe(template)
    spatial = replace(recipe.spatial, harmonic_limit=8)
    product = next(item for item in recipe.products if item.selector == "csr_ddk5")
    observations, masks, declaration = prepare_product(product, spatial, tmp_path, Path.cwd())
    original = read_ewh_reference(product.ewh_reference, Path.cwd())
    return RunSpec(
        "elastic-history-invariance-real-inputs-L8",
        "trend",
        RunInputs(
            (
                *bundled_sources(),
                observations.source(tmp_path),
                masks.source(tmp_path),
                recipe.sources.ddk5_kernel.source(Path.cwd(), role="ddk_kernel"),
            ),
            response.selection,
            original,
            selected_reference(original, response.selection),
            declaration.correction_provenance,
            declaration.ocean_pole_correction_provenance,
        ),
        recipe.convention,
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0.0, recipe.history_method),
            product_time_policy(recipe.time, "ddk5"),
            spatial,
            recipe.normalization,
            recipe.initial_normalization,
        ),
    )


def real_invariance_inputs(
    tmp_path: Path,
) -> tuple[RunSpec, xr.Dataset, PreparedResponse, xr.Dataset]:
    """
    Rebuilds native CSR inputs and elastic responses from workspace sources and retained GRACE.
    """

    unused_reference, response = elastic_reference(tmp_path)
    spec = real_invariance_spec(tmp_path, response)
    inputs, unused_provenance = load_inputs(spec)
    prepared = prepare_history(spec, inputs)
    selected = prepare_response(
        load_response(spec.inputs.response, compact=True),
        spec.inputs.response,
        prepared.geometry,
        8,
    )
    kernel_source = next(item for item in spec.inputs.sources if item.role == "ddk_kernel")
    return spec, inputs, selected, load_ddk_kernel(kernel_source, 5)


def test_real_elastic_history_invariance(tmp_path: Path) -> None:
    """
    Compares final trends across actual Frederikse cases using native CSR geography and pinned DDK.
    """

    spec, inputs, response, kernel = real_invariance_inputs(tmp_path)
    historical = next(item for item in bundled_sources() if item.role == "frederikse_csv")
    results = []
    means = []

    for case in ("mean", "lower", "upper"):

        selected = replace(
            spec,
            settings=replace(
                spec.settings, history=replace(spec.settings.history, history_case=case)
            ),
        )
        inputs["history_mm"] = read_history(historical, selected.settings.history).history_mm
        result = run_compact_pipeline(selected, inputs, response, kernel, BatchPolicy(81, 512, 64))
        slope, mean = compact_final_trend(result, inputs)
        print(
            "REAL ELASTIC FINAL",
            case,
            mean,
            "mm/year",
            "trials",
            len(result.normalization.steps),
            flush=True,
        )
        assert result.normalization.converged
        assert result.payload.native_grid is not None
        assert result.payload.native_grid.shape[1:] == (180, 360)
        results.append((slope, result.payload.masks))
        means.append(mean)
        del result

    for slope, masks in results[1:]:

        np.testing.assert_allclose(slope, results[0][0], rtol=0, atol=5e-5)

        for name in ("degree_one", "leakage"):

            np.testing.assert_array_equal(masks[name], results[0][1][name])

    np.testing.assert_allclose(means, means[0], rtol=0, atol=5e-5)
    (tmp_path / "invariance.json").write_text(
        json.dumps(
            {
                "scope": "real sources, native spatial grid, L=8, 3 samples per Julian year",
                "cases": ["mean", "lower", "upper"],
                "final_ocean_mm_per_year": means,
                "spread_mm_per_year": float(np.ptp(means)),
                "selected_model_sha256": spec.inputs.response.response.model.sha256,
            },
            indent=2,
        )
        + "\n"
    )
