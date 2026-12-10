"""
Checks registration and immutable selection of real synthetic native-grid GRACE exports.
"""

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

from load_models import workflow_inputs
from load_models.study_records import mapping, read_json
from load_models.workflow_inputs import objects, selected_inventory


@pytest.fixture(name="layout")
def layout_fixture(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """
    Loads the shared workspace helper without importing an executable processing script.
    """

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "python_scripts"))
    return importlib.import_module("grace_product_layout")


@pytest.fixture(name="collection")
def collection_fixture(tmp_path: Path, layout: ModuleType) -> tuple[Path, Path, Path, Path]:
    """
    Creates complete native-grid export fixtures with separate DDK5 and MSSA producer evidence.
    """

    mission = tmp_path / "GRACE(-FO)"
    raw = mission / "monthly_downloads/20261115/Data"
    raw.mkdir(parents=True)
    (raw.parent / "SUCCESS").write_text("complete")
    dataset = xr.Dataset(
        {"ewh": (("time", "lat", "lon"), np.zeros((26, 180, 360), dtype=np.float32))},
        coords={"time": np.arange(26), "lat": np.arange(180), "lon": np.arange(360)},
        attrs={"processing_revision": "gia-before-filtering-v2", "processing": "TN-14 PELTIER"},
    )
    runs = []

    for branch in ("ddk5", "mssa"):

        run = mission / "pipeline_validation" / branch
        run.mkdir(parents=True)
        options = {
            "interval": 1,
            "months": None,
            "without_gia": False,
            "pipeline": branch,
            "data_root": str(raw),
            "end_date": "2026-05-31",
        }
        (run / "options.json").write_text(json.dumps(options))
        (run / "coverage.json").write_text(
            json.dumps({centre: {"degree": 96} for centre in layout.CENTRES})
        )
        (run / "inputs.json").write_text('{"raw": "same input identity"}')
        (run / "sources.json").write_text('{"producer": "retained source identity"}')
        (run / "SUCCESS").write_text("complete")

        for name in layout.PRODUCTS[branch]:

            dataset.to_netcdf(run / name, engine="scipy")
        runs.append(run)
    return mission, raw, runs[0], runs[1]


def test_registration_and_selection(
    collection: tuple[Path, Path, Path, Path], layout: ModuleType
) -> None:
    """
    Preserves exports, rejects partial selection and binds both branches to an immutable inventory.
    """

    mission, raw, ddk5, mssa = collection
    assert layout.default_data_root(mission) == raw
    before = {path: layout.file_record(path) for run in (ddk5, mssa) for path in run.iterdir()}
    partial = layout.register_products(mission, {"ddk5": ddk5})

    assert selected_inventory(mission, raw, branches=("ddk5",)) == partial

    with pytest.raises(ValueError, match="requested full-resolution"):

        selected_inventory(mission)
    complete = layout.register_products(mission, {"mssa": mssa})
    assert selected_inventory(mission) == complete
    assert selected_inventory(mission, raw) == complete
    assert layout.default_data_root(mission) == raw
    assert partial.is_file()
    assert layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa}) == complete
    assert all(layout.file_record(path) == record for path, record in before.items())

    with pytest.raises(ValueError, match="differs"):

        selected_inventory(mission, mission / "other/Data")
    complete.write_text("{}")

    with pytest.raises(ValueError, match="checksum"):

        selected_inventory(mission)


def test_rejected_registration_preserves_selection(
    collection: tuple[Path, Path, Path, Path], layout: ModuleType
) -> None:
    """
    Rejects diagnostic, incomplete and mismatched producers without replacing a valid selection.
    """

    mission, unused_raw, ddk5, mssa = collection
    layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa})
    current = mission / "processed/current.json"
    original = current.read_bytes()
    options_path = ddk5 / "options.json"
    original_options = options_path.read_text()

    for changed in ({"months": 2}, {"interval": 10}, {"without_gia": True}):

        options = json.loads(original_options)
        options.update(changed)
        options_path.write_text(json.dumps(options))
        layout.register_completed_run(mission, ddk5)
        assert current.read_bytes() == original

        with pytest.raises(ValueError, match="full-period"):

            layout.register_products(mission, {"ddk5": ddk5})
    options_path.write_text(original_options)
    (ddk5 / "inputs.json").write_text('{"raw": "different bytes"}')

    with pytest.raises(ValueError, match="identical inputs"):

        layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa})
    assert current.read_bytes() == original
    (ddk5 / "SUCCESS").unlink()

    with pytest.raises(ValueError, match="completed run"):

        layout.register_products(mission, {"ddk5": ddk5})


def test_automatic_registration(
    collection: tuple[Path, Path, Path, Path], layout: ModuleType
) -> None:
    """
    Publishes complete branches automatically and keeps their raw snapshot as the default.
    """

    mission, raw, ddk5, mssa = collection
    layout.register_completed_run(mission, ddk5)
    layout.register_completed_run(mission, mssa)
    assert selected_inventory(mission).is_file()
    newer = mission / "monthly_downloads/20261120/Data"
    newer.mkdir(parents=True)
    (newer.parent / "SUCCESS").write_text("complete")
    assert layout.default_data_root(mission) == raw


def test_legacy_registration(collection: tuple[Path, Path, Path, Path], layout: ModuleType) -> None:
    """
    Binds legacy producers to verified raw bytes without rewriting their original records.
    """

    mission, raw, ddk5, mssa = collection
    monthly = raw / "GSM/centre/month.gfc"
    monthly.parent.mkdir(parents=True)
    monthly.write_bytes(b"retained monthly coefficients")
    manifest = {"Data/GSM/centre/month.gfc": layout.file_record(monthly)["sha256"]}

    for run in (ddk5, mssa):

        options = json.loads((run / "options.json").read_text())
        del options["data_root"]
        (run / "options.json").write_text(json.dumps(options))
        (run / "inputs.json").write_text(json.dumps(manifest))
    before = {path: path.read_bytes() for run in (ddk5, mssa) for path in run.iterdir()}

    with pytest.raises(ValueError, match="supply --data-root"):

        layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa})
    inventory = layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa}, raw)
    assert selected_inventory(mission, raw) == inventory
    assert all(
        record["legacy_raw_inputs_verified"] == 1
        for record in objects(mapping(read_json(inventory))["grace_runs"])
    )
    assert all(path.read_bytes() == content for path, content in before.items())
    current = mission / "processed/current.json"
    original = current.read_bytes()
    monthly.write_bytes(b"changed coefficients")

    with pytest.raises(ValueError, match="checksum differs"):

        layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa}, raw)
    assert current.read_bytes() == original
    monthly.unlink()

    with pytest.raises(FileNotFoundError):

        layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa}, raw)
    assert current.read_bytes() == original


@pytest.mark.parametrize("name", ["unrecognised", "Data/GSM/../../../outside"])
def test_invalid_legacy_manifest(
    collection: tuple[Path, Path, Path, Path], layout: ModuleType, name: str
) -> None:
    """
    Rejects absent monthly evidence and paths escaping the declared raw directory.
    """

    mission, raw, ddk5, unused_mssa = collection
    (ddk5 / "inputs.json").write_text(json.dumps({name: "invalid"}))

    with pytest.raises(ValueError, match="manifest|record"):

        layout.verify_legacy_raw_inputs(ddk5, raw)
    assert not (mission / "processed/current.json").exists()


def test_registered_input_adaptation(
    collection: tuple[Path, Path, Path, Path], layout: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Adapts all five registered products using their real sidecars and rejects altered evidence.
    """

    mission, unused_raw, ddk5, mssa = collection
    inventory = layout.register_products(mission, {"ddk5": ddk5, "mssa": mssa})
    resources = mission.parent / "toolbox/resources"
    kernels = resources / "filter/DDK"
    kernels.mkdir(parents=True)
    (resources / "love_numbers").mkdir()
    (resources / "love_numbers/Load_Love2_CF.dat").write_text(
        "# degree 1 in CF\n0 0 0 0\n1 0 0 0.02\n"
    )

    for level in (5, 7):

        (kernels / f"DDK{level}.ddk").write_text("kernel identity fixture")
    monkeypatch.setattr(workflow_inputs, "bundled_sources", lambda: ())
    locations = workflow_inputs.SourceLocations(
        inventory, mission, kernels, mission / "policy.json"
    )
    products, sources = workflow_inputs.audited_products(mission.parent / "adapters", locations)
    assert len(products) == 5
    assert "spatial_geometry" in sources

    for run in objects(mapping(read_json(inventory))["grace_runs"]):

        assert Path(workflow_inputs.producer_coverage(run, ddk5 / "CSR_DDK5.nc").path).parent in {
            ddk5,
            mssa,
        }
    (mssa / "sources.json").write_text("{}")
    products, sources = workflow_inputs.audited_products(
        mission.parent / "ddk5-adapters", replace(locations, products=workflow_inputs.PRODUCTS[:4])
    )
    assert len(products) == 4
    products, sources = workflow_inputs.audited_products(
        mission.parent / "intermediate-adapters",
        replace(locations, products=("CSR_DDK5.nc", "JPL_DDK5.nc")),
    )
    assert {str(mapping(product)["selector"]) for product in products} == {"csr_ddk5", "jpl_ddk5"}

    with pytest.raises(ValueError, match="producer evidence changed"):

        workflow_inputs.audited_products(mission.parent / "changed-adapters", locations)

    monkeypatch.undo()
    products = mapping(
        read_json(
            workflow_inputs.prepare_template(
                mission.parent / "ddk5-template",
                replace(
                    locations,
                    products=workflow_inputs.PRODUCTS[:4],
                    policy=Path(__file__).resolve().parents[1]
                    / "load_models/examples/coarse_study.json",
                ),
                native=True,
            )
        )
    )["product_modes"]
    assert {str(pair["product"]) for pair in objects(products)} == {
        "csr_ddk5",
        "gfz_ddk5",
        "jpl_ddk5",
        "itsg_ddk5",
    }
