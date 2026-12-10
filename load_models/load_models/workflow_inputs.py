"""
Regenerates load-study input adapters from workspace sources and retained GRACE exports.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import xarray as xr

from .inputs import bundled_sources, verify_source
from .pipeline_design import verify_inputs
from .pole_preparation import IERS_POLE_MODEL
from .products import runtime_identity
from .study_preparation import Correction, Grid, ProducerDeclaration, write_dataset
from .study_recipe import EwhRecipe, native_product_selector, read_recipe
from .study_records import (
    FileRef,
    Json,
    atomic_json,
    file_ref,
    mapping,
    read_json,
    study_lock,
    wire,
)
from .workflow_revisions import activate_revision, prepare_revision

PRODUCTS = (
    "CSR_DDK5.nc",
    "GFZ_DDK5.nc",
    "JPL_DDK5.nc",
    "ITSG_DDK5.nc",
    "ENSEMBLE_MSSA.nc",
)

__all__ = [
    "SourceLocations",
    "source_product_files",
    "selected_inventory",
    "verify_run_sidecars",
    "producer_coverage",
    "objects",
    "absolute_ref",
    "conversion_table",
    "adapted_product",
    "audited_products",
    "producer_declaration",
    "prepare_template",
    "write_template",
]


def source_product_files(selectors: tuple[str, ...]) -> tuple[str, ...]:
    """
    Selects distinct native producer files required by a logical GRACE solution inventory.
    """

    files = {
        "filled_mssa" if name == "ENSEMBLE_MSSA.nc" else Path(name).stem.lower(): name
        for name in PRODUCTS
    }
    return tuple(dict.fromkeys(files[native_product_selector(selector)] for selector in selectors))


@dataclass(frozen=True)
class SourceLocations:
    """
    Selects explicit workspace definitions and the retained mission resource tree.
    """

    inventory: Path
    mission: Path
    kernels: Path
    policy: Path
    products: tuple[str, ...] = PRODUCTS


def selected_inventory(
    mission: Path,
    data_root: Path | None = None,
    branches: tuple[str, ...] = ("ddk5", "mssa"),
) -> Path:
    """
    Resolves the verified current collection, rejecting incomplete or incompatible branches.
    """

    directory = mission / "processed"
    current = directory / "current.json"

    if not current.is_file():

        raise FileNotFoundError(
            f"No registered GRACE collection at {current}; register completed DDK5 and MSSA runs."
        )
    selection = mapping(read_json(current))
    relative = selection.get("inventory")

    if not isinstance(relative, str):

        raise ValueError("Registered GRACE selection has no immutable inventory.")
    path = (directory / relative).resolve()

    if not path.is_relative_to((directory / "collections").resolve()):

        raise ValueError("Registered inventory must belong to processed/collections.")

    if hashlib.sha256(path.read_bytes()).hexdigest() != path.parent.name:

        raise ValueError("Registered inventory checksum differs from its collection identity.")
    runs = objects(mapping(read_json(path))["grace_runs"])

    runs = [run for run in runs if run.get("branch") in branches]

    if (
        not branches
        or len(runs) != len(branches)
        or {str(run.get("branch")) for run in runs} != set(branches)
    ):

        raise ValueError(
            "Register requested full-resolution DDK5 and MSSA runs before preparation."
        )

    for key in ("data_root", "end_date", "input_signature"):

        if any(run.get(key) != runs[0].get(key) for run in runs[1:]):

            raise ValueError(f"Registered DDK5 and MSSA have different {key} values.")
    raw = runs[0].get("data_root")

    if not isinstance(raw, str):

        raise ValueError("Registered GRACE collection has no raw input directory.")

    if data_root is not None and Path(raw).resolve() != data_root.resolve():

        raise ValueError(f"Selected raw snapshot differs from registered GRACE inputs: {raw}.")
    return path


def objects(value: Json) -> list[dict[str, Json]]:
    """
    Checks object arrays at the pinned JSON inventory boundary.
    """

    if not isinstance(value, list):

        raise ValueError("Expected an audited object array.")
    return [mapping(item) for item in value]


def absolute_ref(path: Path, role: str, citation: str) -> FileRef:
    """
    Pins real input bytes and retains an explicit interpretation.
    """

    return replace(file_ref(path, path.parent, role), path=str(path), citation=citation)


def conversion_table(root: Path, mission: Path) -> Path:
    """
    Preserves the original CF conversion table with a pinned NetCDF adaptation.
    """

    table = mission / "resources/love_numbers/Load_Love2_CF.dat"

    if "degree 1 in CF" not in table.read_text().splitlines()[0]:

        raise ValueError("Expected the original CF degree-one conversion table.")
    raw = np.loadtxt(table)
    path = root / "inputs/source_ewh_reference.nc"
    reference = xr.Dataset(
        {"load_k": ("degree", raw[:, 3], {"units": "1"})},
        coords={"degree": raw[:, 0].astype(int)},
    )
    reference.attrs["source"] = json.dumps(
        wire(absolute_ref(table, "conversion", "Gegout CF table"))
    )
    write_dataset(reference, path)
    return path


def adapted_product(
    root: Path,
    source: FileRef,
    coverage: FileRef,
    geometry: FileRef,
    reference_path: Path,
) -> Json:
    """
    Writes only new metadata adapters and retains truthful producer and pole evidence.
    """

    original = Path(source.path)
    selector = "filled_mssa" if original.name == "ENSEMBLE_MSSA.nc" else original.stem.lower()

    with xr.open_dataset(original) as dataset:

        if (
            dataset.attrs.get("processing_revision") != "gia-before-filtering-v2"
            or "TN-14" not in dataset.attrs.get("processing", "")
            or "PELTIER" not in dataset.attrs.get("processing", "")
        ):

            raise ValueError(f"Missing audited TN-14/GIA processing evidence: {original}.")
        declaration = producer_declaration(dataset, geometry, source, selector)

    declaration_path = root / f"inputs/{selector}-declaration.json"
    producer_path = root / f"inputs/{selector}-evidence.json"
    atomic_json(declaration_path, declaration)
    atomic_json(
        producer_path,
        {
            selector: {"declaration": declaration},
            "source": wire(source),
            "coverage": wire(coverage),
            "adaptation": "W6 metadata adapter; source bytes unchanged; no new pole claim",
        },
    )
    return {
        "selector": selector,
        "source": wire(source),
        "producer_record": wire(
            absolute_ref(producer_path, "producer_record", "W6 audited adapter")
        ),
        "declarations": wire(
            absolute_ref(declaration_path, "declarations", "Explicit W6 declarations")
        ),
        "ewh_reference": wire(
            EwhRecipe(
                source=absolute_ref(reference_path, "ewh_reference", "Original CF k table"),
                variable="load_k",
                earth_radius_m=6371000.0,
                earth_density_kg_m3=5514.0,
                water_density_kg_m3=1000.0,
                reference_frame="CF",
            )
        ),
    }


def verify_run_sidecars(run: dict[str, Json]) -> None:
    """
    Checks every retained producer sidecar against the registered collection.
    """

    if run.get("retained_sidecars") is not True:

        return

    for record in objects(run["sidecars"]):

        path = Path(str(record["path"]))
        actual = absolute_ref(path, "producer_record", "Registered GRACE producer evidence")

        if actual.sha256 != record["sha256"] or actual.size_bytes != record["bytes"]:

            raise ValueError(f"Registered GRACE producer evidence changed: {path}.")


def producer_coverage(run: dict[str, Json], original: Path) -> FileRef:
    """
    Uses retained producer coverage for new collections and source fixtures for historical audits.
    """

    record = next(
        item for item in objects(run["sidecars"]) if Path(str(item["path"])).name == "coverage.json"
    )
    path = (
        Path(str(record["path"]))
        if run.get("retained_sidecars") is True
        else Path(__file__).resolve().parents[1]
        / "fixtures/grace_producers"
        / original.parent.name
        / "coverage.json"
    )
    coverage = absolute_ref(path, "coverage", "GRACE producer coverage")

    if coverage.sha256 != record["sha256"]:

        raise ValueError(f"Audited GRACE coverage checksum mismatch: {original.parent}.")
    return coverage


def audited_products(root: Path, locations: SourceLocations) -> tuple[list[Json], dict[str, Json]]:
    """
    Adapts actual audited exports without rewriting observations or processing claims.
    """

    inventory = mapping(read_json(locations.inventory))
    mission = locations.mission
    geometry = absolute_ref(
        Path(__file__).parent / "data/geopandas-continents.zip",
        "spatial_geometry",
        "Original unbuffered land polygons",
    )

    if geometry.sha256 != "1926c621afd6ac67c3f36639bb1236134a48d82226dc675d3e3df53d02d2a3de":

        raise ValueError("Bundled land polygon checksum mismatch.")
    products: list[Json] = []

    for run in objects(inventory["grace_runs"])[:2]:

        if not any(
            Path(str(record["path"])).name in locations.products for record in objects(run["files"])
        ):

            continue
        verify_run_sidecars(run)

        for record in objects(run["files"]):

            original = Path(str(record["path"]))

            if original.name not in locations.products:

                continue
            path = mission / original.relative_to(Path(str(inventory["root"])) / "GRACE(-FO)")
            source = absolute_ref(path, "contemporary", "Audited native GRACE producer export")

            if source.sha256 != record["sha256"] or source.size_bytes != record["bytes"]:

                raise ValueError(f"Audited GRACE export checksum mismatch: {path}.")
            coverage = producer_coverage(run, original)

            if not all(
                mapping(mapping(read_json(Path(coverage.path)))[centre])["degree"] == 96
                for centre in ("CSR", "GFZ", "JPL", "ITSG")
            ):

                raise ValueError("Audited GRACE coverage must declare degree 96.")
            products.append(
                adapted_product(
                    root,
                    source,
                    coverage,
                    geometry,
                    conversion_table(root, locations.kernels.parents[2]),
                )
            )

    expected = {
        "filled_mssa" if name == "ENSEMBLE_MSSA.nc" else Path(name).stem.lower()
        for name in locations.products
    }

    if (
        len(products) != len(expected)
        or {str(mapping(product)["selector"]) for product in products} != expected
    ):

        raise ValueError("Expected every selected distinct audited GRACE product.")
    kernels = locations.kernels
    sources: dict[str, Json] = {}

    for source in bundled_sources():

        if source.role in ("frederikse_csv", "pole_c01"):

            verify_source(source)
            sources[source.role] = wire(
                replace(
                    absolute_ref(source.path, source.role, source.citation),
                    transformations=source.transformations,
                )
            )

    sources.update(
        {
            "spatial_geometry": wire(geometry),
            **{
                f"ddk{level}_kernel": wire(
                    absolute_ref(kernels / f"DDK{level}.ddk", "ddk_kernel", f"Pinned DDK{level}")
                )
                for level in (5, 7)
            },
        }
    )
    return products, sources


def producer_declaration(
    dataset: xr.Dataset, geometry: FileRef, source: FileRef, selector: str
) -> dict[str, Json]:
    """
    Separates observed producer corrections from the approved conventional-pole assumption.
    """

    return wire(
        ProducerDeclaration(
            schema="load.study.producer/v1",
            units="mm",
            reference_frame="CF",
            normalization="4pi",
            condon_shortley_phase=False,
            longitude_direction="east",
            harmonic_limit=96,
            grid=Grid(
                tuple(float(value) for value in dataset.lat.values),
                tuple(float(value) for value in dataset.lon.values),
            ),
            dates=tuple(dataset.time.values.astype("datetime64[s]").astype(str)),
            interpolation_variable="interpolated",
            mask_source=geometry,
            upstream_corrections=tuple(Correction(name, True, source) for name in ("TN-14", "GIA")),
            conventional_pole_model=IERS_POLE_MODEL,
            correction_provenance=(
                "Approved IERS 2018/k2 reconstruction assumption; " "centre solid model unreported"
            ),
            ocean_pole_correction_provenance=(
                "Retain upstream ocean correction; centre model unreported; " "no new correction"
            ),
            ddk=7 if selector == "filled_mssa" else 5,
        )
    )


def prepare_template(root: Path, locations: SourceLocations, native: bool = False) -> Path:
    """
    Regenerates the template entry point while retaining immutable adapters and earlier templates.
    """

    root = root.resolve()
    configuration = {
        "locations": {
            "inventory": str(locations.inventory.resolve()),
            "mission": str(locations.mission.resolve()),
            "kernels": str(locations.kernels.resolve()),
            "policy": str(locations.policy.resolve()),
        },
        "native": native,
        "products": list(locations.products),
        "definitions": [
            wire(absolute_ref(path, "definition", "Workflow input revision"))
            for path in (
                locations.inventory,
                locations.policy,
                locations.kernels / "DDK5.ddk",
                locations.kernels / "DDK7.ddk",
                locations.kernels.parents[2] / "resources/love_numbers/Load_Love2_CF.dat",
                *(source.path for source in bundled_sources()),
            )
        ],
    }
    revision = prepare_revision(root, configuration, runtime_identity())

    with study_lock(root, "inputs"):

        template = write_template(revision, locations, native)
        atomic_json(root / "load-template.json", read_json(template), replace=True)
        activate_revision(root, revision)
    return root / "load-template.json"


def write_template(root: Path, locations: SourceLocations, native: bool = False) -> Path:
    """
    Publishes regenerable adapters and a template without requiring an existing ALNA collection.
    """

    root = root.resolve()
    products, sources = audited_products(root, locations)
    value = mapping(read_json(locations.policy))
    value.update({"study": "load-workflow-inputs", "products": products, "sources": sources})
    value["product_modes"] = [
        pair
        for pair in objects(value["product_modes"])
        if pair["product"] in [mapping(product)["selector"] for product in products]
    ]
    # The pipeline replaces this declaration with its newly computed collection before consumption.
    value["collection"] = {
        "path": str(root / "pending-collection.json"),
        "sha256": "0" * 64,
        "size_bytes": 0,
        "role": "collection",
        "citation": "Future pipeline collection; unavailable until producer completion",
        "transformations": [],
    }

    if native:

        grids = []

        for product in products:

            source = mapping(mapping(product)["source"])

            with xr.open_dataset(str(source["path"])) as dataset:

                grids.append((dataset.lat.values.copy(), dataset.lon.values.copy()))

        for grid in grids[1:]:

            if not all(np.array_equal(a, b) for a, b in zip(grids[0], grid, strict=True)):

                raise ValueError("Native GRACE product grids must agree exactly.")
        spatial = mapping(value["spatial"])
        spatial.update(
            {
                "harmonic_limit": 96,
                "quadrature_latitudes": [float(item) for item in grids[0][0]],
                "quadrature_longitudes": [float(item) for item in grids[0][1]],
            }
        )
    path = root / "load-template.json"
    atomic_json(path, value)
    verify_inputs(read_recipe(path))
    return path
