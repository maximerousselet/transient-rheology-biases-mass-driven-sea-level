"""
Checks the dedicated continental experiment's conservation, frozen identities and preparation.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from tests_studies import identity_kernel, pin, preparation_recipe

from load_models import studies
from load_models.continental import uniform_continental_observations
from load_models.manuscript_products import (
    control_recipe_identity,
    matched_spatial_experiment,
    read_manuscript_dataset,
    require_native_task,
    scalar_ensemble,
    select_manuscript_solutions,
    write_manuscript_dataset,
)
from load_models.study_recipe import (
    Product,
    ProductMode,
    UniformContinentalRecipe,
    available_products,
    decode_recipe,
    expand_hypotheses,
)
from load_models.study_records import atomic_json, mapping, read_json, wire


@pytest.mark.parametrize("repetitions", [1, 3])
def test_manuscript_solution_partition(repetitions: int) -> None:
    """
    Partitions a five-solution study without changing values, missing cells or source counts.
    """

    products = ["csr_ddk5", "jpl_ddk5", "gfz_ddk5", "filled_mssa", "uniform_ddk5"] * repetitions
    values = np.arange(len(products) * 2, dtype=float).reshape(-1, 2)
    values[-1] = np.nan
    ensemble = xr.Dataset(
        {"trend": (("sample", "stage"), values)},
        coords={
            "sample": np.arange(len(products)),
            "stage": ["initial", "final"],
            "product": ("sample", products),
        },
        attrs={"requested": len(products), "completed": len(products) - 1},
    )
    native = select_manuscript_solutions(ensemble)
    uniform = select_manuscript_solutions(ensemble, uniform=True)
    assert native.sizes["sample"] == repetitions * 4
    assert uniform.sizes["sample"] == repetitions
    assert native.attrs["completed"] + uniform.attrs["completed"] == len(products) - 1
    assert uniform.attrs["source_requested"] == len(products)
    assert uniform.attrs["source_completed"] == len(products) - 1
    xr.testing.assert_equal(
        xr.concat([native, uniform], dim="sample").sortby("sample").trend, ensemble.trend
    )
    assert ensemble.attrs == {"requested": len(products), "completed": len(products) - 1}


def test_manuscript_missing_solution_and_uniform_reference(tmp_path: Path) -> None:
    """
    Rejects absent S10 samples and artificial reference tasks in ordinary manuscript figures.
    """

    ensemble = xr.Dataset(
        {"trend": (("sample", "stage"), [[1.0]])},
        coords={"sample": [0], "stage": ["final"], "product": ("sample", ["csr_ddk5"])},
    )

    with pytest.raises(ValueError, match="No samples"):

        select_manuscript_solutions(ensemble, uniform=True)

    atomic_json(tmp_path / "tasks/native.json", {"product": {"selector": "csr_ddk5"}})
    atomic_json(tmp_path / "tasks/uniform.json", {"product": {"selector": "uniform_ddk5"}})
    require_native_task(tmp_path, "native")

    with pytest.raises(ValueError, match="exclude artificial UNIFORM"):

        require_native_task(tmp_path, "uniform")


def test_uniform_continental_conservation() -> None:
    """
    Preserves ocean cells, domain integrals and dates while making continental fields constant.
    """

    field = xr.DataArray(
        np.arange(12, dtype=np.float32).reshape(2, 2, 3),
        dims=("time", "lat", "lon"),
        attrs={"units": "mm"},
    )
    prepared = xr.Dataset(
        {"ewh": field, "interpolated": ("time", [0, 1])},
        coords={"time": [0, 1], "lat": [-30, 30], "lon": [0, 120, 240]},
    )
    masks = xr.Dataset(
        {
            "ocean": (("lat", "lon"), [[0, 0, 1], [1, 0, 1]]),
            "cell_area_m2": (("lat", "lon"), [[1, 2, 1], [1, 3, 1]]),
        },
        coords={"lat": prepared.lat, "lon": prepared.lon},
    )
    before = prepared.copy(deep=True)
    result = uniform_continental_observations(prepared, masks)
    ocean = masks.ocean.astype(bool)
    np.testing.assert_array_equal(
        result.ewh.values[:, ocean.values], prepared.ewh.values[:, ocean.values]
    )
    np.testing.assert_allclose(
        (result.ewh * masks.cell_area_m2).sum(("lat", "lon")),
        (prepared.ewh * masks.cell_area_m2).sum(("lat", "lon")),
    )
    np.testing.assert_allclose(np.ptp(result.ewh.values[:, ~ocean.values], axis=1), 0)
    xr.testing.assert_identical(result.interpolated, prepared.interpolated)
    xr.testing.assert_identical(prepared, before)
    assert result.ewh.dtype == np.float32


def test_uniform_recipe_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Produces distinct tasks and prepared bytes through the existing study producer.
    """

    baseline = preparation_recipe(tmp_path)
    experiment = decode_recipe(
        {
            **wire(baseline),
            "study": "uniform-intermediate",
            "spatial_hypothesis": "uniform_continents/v1",
        }
    )
    assert isinstance(experiment, UniformContinentalRecipe)
    controls = expand_hypotheses(baseline, (("target", "elastic"),))
    variants = expand_hypotheses(experiment, (("target", "elastic"),))
    assert not {row.task_id for row in controls} & {row.task_id for row in variants}
    expected = {
        key: value
        for key, value in wire(experiment).items()
        if key not in ("study", "spatial_hypothesis")
    }
    assert expected == {key: value for key, value in wire(baseline).items() if key != "study"}
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    prepared = studies.prepare_study(experiment, tmp_path / "uniform-study")
    task = mapping(read_json(prepared.root / "tasks" / f"{prepared.task_ids[0]}.json"))
    inputs = task["prepared_sources"]
    assert isinstance(inputs, list)
    path = prepared.root / str(mapping(inputs[0])["path"])

    with xr.open_dataset(path) as observations:

        assert observations.attrs["spatial_hypothesis"] == "uniform_continents/v1"

    recipe_path = tmp_path / "uniform.json"
    atomic_json(recipe_path, wire(experiment))
    assert studies.read_recipe(recipe_path) == experiment


@pytest.mark.parametrize("artificial", [False, True])
def test_spatial_pairing_and_portable_axes(tmp_path: Path, artificial: bool) -> None:
    """
    Round-trips formula axes and joins shuffled experiment cells without using task-name order.
    """

    reference = xr.Dataset(
        {"trend": (("sample", "stage"), np.arange(4.0).reshape(4, 1))},
        coords={
            "sample": ["e0", "e1", "a0", "a1"],
            "stage": ["after_leakage_correction_load"],
            "family": ("sample", ["Elastic", "Elastic", "Combined", "Combined"]),
            r"\alpha^{ASTHENOSPHERE_0}": ("sample", [0, 1, 0, 1]),
            "spatial_hypothesis": ("sample", ["native"] * 4),
        },
    )
    source = reference.copy(deep=True)
    path = tmp_path / "scientific-axes.nc"
    write_manuscript_dataset(reference, path)
    restored = read_manuscript_dataset(path)
    xr.testing.assert_identical(restored, source)
    xr.testing.assert_identical(reference, source)
    reference = reference.assign_coords(product=("sample", ["csr_ddk5"] * 4))
    reference.attrs["control_recipe_identities"] = ["same-control"]
    uniform = reference.isel(sample=[3, 0, 2, 1]).copy(deep=True)
    uniform["trend"] += 2
    uniform = uniform.assign_coords(spatial_hypothesis=("sample", ["uniform_continents/v1"] * 4))

    if artificial:

        uniform = uniform.assign_coords(product=("sample", ["uniform_ddk5"] * 4))

    paired = matched_spatial_experiment(reference, uniform)
    np.testing.assert_array_equal(paired.uniform - paired.reference, np.full((4, 1), 2))
    uniform["trend"][0, 0] = np.nan

    with pytest.raises(ValueError, match="completed"):

        matched_spatial_experiment(reference, uniform)


def test_ensemble_rejects_mixed_processing_policies(tmp_path: Path) -> None:
    """
    Rejects an unplotted temporal change before reading any numerical product or ALNA collection.
    """

    roots = (tmp_path / "first", tmp_path / "second")

    for index, root in enumerate(roots):

        root.mkdir()
        atomic_json(root / "study.json", {"recipe": {"time": index, "products": []}})

    with pytest.raises(ValueError, match="identical fixed"):

        scalar_ensemble(roots, tmp_path / "unread-producer")


def csr_product(original: Product, root: Path) -> Product:
    """
    Pins a synthetic CSR DDK5 declaration using the existing native preparation fixture.
    """

    declaration = mapping(read_json(Path(original.declarations.path)))
    declaration["ddk"] = 5
    return replace(
        original,
        selector="csr_ddk5",
        declarations=pin(root / "csr-declaration.json", declaration),
        producer_record=pin(root / "csr-evidence.json", {"csr_ddk5": {"declaration": declaration}}),
    )


def prepared_observations(study: studies.LoadStudy) -> dict[str, xr.Dataset]:
    """
    Reads each selected product's frozen prepared observations from its task binding.
    """

    fields = {}

    for task_id in study.task_ids:

        task = mapping(read_json(study.root / "tasks" / f"{task_id}.json"))
        selector = str(mapping(task["product"])["selector"])
        inputs = task["prepared_sources"]
        assert isinstance(inputs, list)

        with xr.open_dataset(study.root / str(mapping(inputs[0])["path"])) as observations:

            fields[selector] = observations.load()

    return fields


def test_uniform_solution_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prepares native CSR and artificial uniform side by side using DDK5 and distinct identities.
    """

    baseline = preparation_recipe(tmp_path)
    csr = csr_product(baseline.products[0], tmp_path)
    uniform = available_products((csr,))["uniform_ddk5"]
    recipe = replace(
        baseline,
        products=(csr, uniform),
        product_modes=(ProductMode("csr_ddk5", "trend"), ProductMode("uniform_ddk5", "trend")),
    )
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)
    prepared = studies.prepare_study(recipe, tmp_path / "mixed-study")
    fields = prepared_observations(prepared)
    native = fields["csr_ddk5"]
    artificial = fields["uniform_ddk5"]
    assert artificial.attrs["artificial_source_solution"] == "csr_ddk5"
    assert artificial.attrs["ddk"] == 5
    assert native.attrs.get("spatial_hypothesis", "native") == "native"
    assert artificial.attrs["spatial_hypothesis"] == "uniform_continents/v1"
    assert not np.array_equal(native.ewh, artificial.ewh)
    assert uniform.source == csr.source
    control = replace(recipe, products=(csr,), product_modes=(ProductMode("csr_ddk5", "trend"),))
    experiment = replace(
        recipe, products=(uniform,), product_modes=(ProductMode("uniform_ddk5", "trend"),)
    )
    assert control_recipe_identity(wire(control)) == control_recipe_identity(wire(experiment))
    assert {row.task_id for row in expand_hypotheses(control, (("target", "elastic"),))}.isdisjoint(
        row.task_id for row in expand_hypotheses(experiment, (("target", "elastic"),))
    )
    assert decode_recipe(wire(recipe)) == recipe

    with pytest.raises(ValueError, match="Unsupported"):

        replace(experiment, product_modes=(ProductMode("uniform_ddk5", "monthly"),))


def test_uniform_rejects_ddk7(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Rejects DDK7 producer inputs even when labelled as the artificial uniform solution.
    """

    baseline = preparation_recipe(tmp_path)
    csr = csr_product(baseline.products[0], tmp_path)
    declaration = mapping(read_json(Path(csr.declarations.path)))
    declaration["ddk"] = 7
    wrong = replace(
        csr,
        selector="uniform_ddk5",
        declarations=pin(tmp_path / "wrong-declaration.json", declaration),
        producer_record=pin(
            tmp_path / "wrong-evidence.json", {"csr_ddk5": {"declaration": declaration}}
        ),
    )
    experiment = replace(
        baseline, products=(wrong,), product_modes=(ProductMode("uniform_ddk5", "trend"),)
    )
    monkeypatch.setattr(studies, "load_ddk_kernel", identity_kernel)

    with pytest.raises(ValueError, match="Producer declarations"):

        studies.prepare_study(experiment, tmp_path / "wrong-study")
