"""
Fingerprints processed GRACE files and decoded arrays with bounded memory and portable identities.
"""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import xarray as xr

from load_models.numerical_comparison import compare_values, grace_ocean_trends

Json = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
SCHEMA = "grace.product-hashes/v1"
CHUNK_BYTES = 8 * 1024 * 1024

__all__ = [
    "ProductInput",
    "read_object",
    "registered_products",
    "study_products",
    "fingerprint",
    "array_fingerprint",
    "build_manifest",
    "compare_manifests",
    "Json",
    "content_digest",
    "compare_products",
    "SCHEMA",
    "CHUNK_BYTES",
    "ArrayFingerprint",
    "object_value",
    "owned",
    "digest_file",
    "blocks",
    "canonical_bytes",
    "manifest_products",
    "array_record",
    "selected_study",
    "study_evidence",
    "numerical_products",
    "numerical_comparison",
    "numerical_variable",
    "grace_trend_report",
]


@dataclass(frozen=True)
class ProductInput:
    """
    Identifies one actual product and optionally the bytes recorded by its consuming study.
    """

    path: Path
    recorded_sha256: str | None = None


class ArrayFingerprint(TypedDict):
    """
    Records decoded array structure, physical units and a canonical value hash.
    """

    dims: list[str]
    shape: list[int]
    dtype: str
    units: str
    sha256: str


def read_object(path: Path) -> dict[str, Json]:
    """
    Requires a JSON object without trusting machine-specific paths during comparison.
    """

    with path.open(encoding="utf-8") as stream:

        value: Json = json.load(stream)

    if isinstance(value, dict):

        return value
    raise ValueError(f"Expected a JSON object: {path}.")


def object_value(value: Json) -> dict[str, Json]:
    """
    Validates nested provenance and manifest records at their external boundary.
    """

    if not isinstance(value, dict):

        raise ValueError("Expected a JSON object in the product inventory.")
    return value


def owned(root: Path, relative: str) -> Path:
    """
    Restricts inventory pointers to the selected study or registered collection directory.
    """

    path = (root / relative).resolve()

    if not path.is_relative_to(root.resolve()):

        raise ValueError("Inventory pointer escapes its owning directory.")
    return path


def registered_products(mission: Path, branch: str | None = None) -> list[ProductInput]:
    """
    Selects every NetCDF product actually recorded by the current GRACE registration.
    """

    current = read_object(mission / "processed/current.json")
    branches = object_value(current.get("branches"))

    if branch is not None:

        if branch not in branches:

            raise ValueError(f"Missing registered GRACE branch: {branch}.")
        branches = {branch: branches[branch]}
    products = []

    for evidence in branches.values():

        files = object_value(evidence).get("files")

        if not isinstance(files, list):

            raise ValueError("Registered branch has no product file list.")

        for item in files:

            record = object_value(item)
            products.append(ProductInput(Path(str(record["path"])), str(record["sha256"])))
    return products


def selected_study(study: Path) -> Path:
    """
    Resolves the selected immutable revision without searching unrelated historical runs.
    """

    if (study / "current.json").is_file():

        reference = object_value(read_object(study / "current.json")["revision"])
        study = owned(study, str(reference["path"])).parent
    return study


def study_evidence(study: Path) -> dict[str, Json]:
    """
    Retains the source/runtime identity recorded at execution, rather than today's code versions.
    """

    revision = selected_study(study)
    record = (
        read_object(revision / "revision.json") if (revision / "revision.json").is_file() else {}
    )
    return {"name": study.name, "revision": revision.name, "runtime": record.get("runtime")}


def study_products(study: Path) -> list[ProductInput]:
    """
    Selects original GRACE products from the chosen study revision, without reading load payloads.
    """

    study = selected_study(study)
    completion = study / "pipeline-completion.json"
    directories = [study]

    if completion.is_file():

        studies = read_object(completion).get("studies")

        if not isinstance(studies, list):

            raise ValueError("Pipeline completion has no study inventory.")
        directories = [owned(study, str(object_value(item)["study"])) for item in studies]
    products = set()

    for directory in directories:

        tasks = read_object(directory / "study.json").get("requested_task_ids")

        if not isinstance(tasks, list) or not tasks:

            raise ValueError("Study has no requested task inventory.")

        for task in tasks:

            record = read_object(owned(directory, f"tasks/{task}.json"))
            source = object_value(object_value(record["product"])["source"])
            products.add(ProductInput(Path(str(source["path"])), str(source["sha256"])))
    return sorted(products, key=lambda product: str(product.path))


def digest_file(path: Path) -> str:
    """
    Recomputes SHA256 from file bytes rather than trusting recorded hashes or timestamps.
    """

    with path.open("rb") as stream:

        return hashlib.file_digest(stream, "sha256").hexdigest()


def blocks(variable: xr.Variable, chunk_bytes: int) -> Iterator[np.ndarray]:
    """
    Reads bounded leading-axis slices without materializing an entire time-by-grid variable.
    """

    if not variable.ndim:

        yield np.asarray(variable.values)
        return
    width = max(
        1, chunk_bytes // max(1, int(np.prod(variable.shape[1:])) * variable.dtype.itemsize)
    )

    for start in range(0, variable.shape[0], width):

        yield np.asarray(variable.isel({variable.dims[0]: slice(start, start + width)}).values)


def canonical_bytes(values: np.ndarray) -> bytes:
    """
    Normalizes byte order and Gregorian datetime resolution while preserving numeric precision.
    """

    if values.dtype.kind in "mM":

        values = values.astype("datetime64[ns]" if values.dtype.kind == "M" else "timedelta64[ns]")

    if values.dtype.kind in "OUS":

        encoded = bytearray()

        for item in values.flat:

            if not isinstance(item, (str, bytes)):

                raise ValueError("Only string object arrays are supported in GRACE products.")
            content = item.encode("utf-8") if isinstance(item, str) else item
            encoded.extend(len(content).to_bytes(8, "little"))
            encoded.extend(content)
        return bytes(encoded)
    return values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes(order="C")


def array_fingerprint(variable: xr.Variable, chunk_bytes: int = CHUNK_BYTES) -> ArrayFingerprint:
    """
    Hashes decoded values, dimensions, dtype and units independently of NetCDF storage encoding.
    """

    dtype = variable.dtype.newbyteorder("<").str

    if variable.dtype.kind in "OUS":

        dtype = "utf8"

    elif variable.dtype.kind in "mM":

        dtype = "datetime64[ns]" if variable.dtype.kind == "M" else "timedelta64[ns]"
    record: ArrayFingerprint = {
        "dims": list(map(str, variable.dims)),
        "shape": list(variable.shape),
        "dtype": dtype,
        "units": str(variable.attrs.get("units", "")),
        "sha256": "",
    }
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())

    for values in blocks(variable, chunk_bytes):

        digest.update(canonical_bytes(values))
    record["sha256"] = digest.hexdigest()
    return record


def array_record(variable: xr.Variable) -> dict[str, Json]:
    """
    Converts the typed fingerprint to the portable JSON manifest vocabulary.
    """

    record = array_fingerprint(variable)
    return {
        "dims": list(record["dims"]),
        "shape": list(record["shape"]),
        "dtype": record["dtype"],
        "units": record["units"],
        "sha256": record["sha256"],
    }


def content_digest(value: Json) -> str:
    """
    Hashes the canonical JSON structure around decoded scientific arrays.
    """

    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(product: ProductInput) -> dict[str, Json]:
    """
    Fingerprints one stable file, including coordinates and recorded producer sidecar identities.
    """

    path = product.path.resolve()
    before = path.stat()
    file_hash = digest_file(path)

    with xr.open_dataset(path) as dataset:

        arrays: dict[str, Json] = {
            str(name): array_record(dataset.variables[name])
            for name in sorted(dataset.variables, key=str)
        }
        coordinates: list[Json] = [str(name) for name in sorted(dataset.coords, key=str)]
        coverage: list[Json] = (
            [str(dataset.time.values[0]), str(dataset.time.values[-1])]
            if "time" in dataset.coords and dataset.time.size
            else []
        )
    after = path.stat()

    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
        after.st_ino,
    ):

        raise ValueError(f"Product changed while hashing: {path}.")
    return {
        "path": str(path),
        "bytes": before.st_size,
        "file_sha256": file_hash,
        "recorded_sha256": product.recorded_sha256,
        "matches_recorded_input": (
            None if product.recorded_sha256 is None else file_hash == product.recorded_sha256
        ),
        "arrays": arrays,
        "coordinate_names": coordinates,
        "data_sha256": content_digest({"coordinates": coordinates, "arrays": arrays}),
        "time_coverage": coverage,
        "producer_sidecars": {
            name: digest_file(path.parent / name) if (path.parent / name).is_file() else None
            for name in ("inputs.json", "sources.json", "options.json", "coverage.json")
        },
    }


def build_manifest(products: list[ProductInput]) -> dict[str, Json]:
    """
    Creates a portable, nonempty product inventory keyed by logical NetCDF basename.
    """

    if not products:

        raise ValueError("No processed GRACE products were selected.")
    records: dict[str, Json] = {}

    for product in products:

        name = product.path.name

        if name in records:

            raise ValueError(f"More than one source was selected for product {name}.")
        records[name] = fingerprint(product)
    return {"schema": SCHEMA, "products": records}


def manifest_products(manifest: dict[str, Json]) -> dict[str, dict[str, Json]]:
    """
    Rejects empty inventories and malformed fingerprints before reporting equality.
    """

    products = object_value(manifest.get("products"))

    if manifest.get("schema") != SCHEMA or not products:

        raise ValueError("Unsupported or empty GRACE hash manifest.")
    records = {name: object_value(value) for name, value in products.items()}

    for record in records.values():

        for name in ("file_sha256", "data_sha256"):

            value = record.get(name)

            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):

                raise ValueError("Invalid product hash in manifest.")
        arrays = object_value(record.get("arrays"))
        coordinates = record.get("coordinate_names")

        if not arrays or not isinstance(coordinates, list):

            raise ValueError("Manifest is missing its scientific array inventory.")

        if content_digest({"coordinates": coordinates, "arrays": arrays}) != record["data_sha256"]:

            raise ValueError("Manifest array inventory checksum does not match.")
    return records


def compare_products(
    name: str, a: dict[str, Json], b: dict[str, Json]
) -> tuple[list[str], list[str]]:
    """
    Reports a product's numeric variables and independent producer/container evidence.
    """

    differences, notes = [], []

    if a["data_sha256"] != b["data_sha256"]:

        arrays_a, arrays_b = object_value(a.get("arrays")), object_value(b.get("arrays"))
        changed = [
            key
            for key in sorted(arrays_a.keys() | arrays_b.keys())
            if arrays_a.get(key) != arrays_b.get(key)
        ]
        differences.append(
            f"{name}: decoded arrays differ: {', '.join(changed) or 'coordinate roles'}; "
            f"coverage {a.get('time_coverage')} versus {b.get('time_coverage')}."
        )

    if a["file_sha256"] != b["file_sha256"]:

        notes.append(f"{name}: file bytes differ.")

    sidecars_a = object_value(a.get("producer_sidecars"))
    sidecars_b = object_value(b.get("producer_sidecars"))

    for sidecar in sorted(sidecars_a.keys() | sidecars_b.keys()):

        if sidecars_a.get(sidecar) != sidecars_b.get(sidecar):

            notes.append(f"{name}: producer {sidecar} fingerprint differs.")

    return differences, notes


def compare_manifests(
    first: dict[str, Json], second: dict[str, Json]
) -> tuple[list[str], list[str]]:
    """
    Separates scientific array differences from container/provenance differences and stale inputs.
    """

    left, right = manifest_products(first), manifest_products(second)
    differences, notes = [], []

    if left.keys() != right.keys():

        differences.append(f"Product inventories differ: {sorted(left)} versus {sorted(right)}.")

    for name in sorted(left.keys() & right.keys()):

        changed, product_notes = compare_products(name, left[name], right[name])
        differences.extend(changed)
        notes.extend(product_notes)

    for label, records in (("first", left), ("second", right)):

        for name, record in records.items():

            if record.get("matches_recorded_input") is False:

                differences.append(
                    f"{label}/{name}: current bytes differ from the "
                    "recorded study/registration input."
                )
    runtime_a = object_value(first["study"]).get("runtime") if "study" in first else None
    runtime_b = object_value(second["study"]).get("runtime") if "study" in second else None

    if runtime_a != runtime_b:

        if isinstance(runtime_a, dict) and isinstance(runtime_b, dict):

            changed = sorted(
                key
                for key in runtime_a.keys() | runtime_b.keys()
                if runtime_a.get(key) != runtime_b.get(key)
            )
            notes.append(f"Recorded load-study source/runtime differences: {', '.join(changed)}.")

        else:

            notes.append("Recorded load-study source/runtime evidence is missing on one side.")

    return differences, notes


def numerical_products(selection: Path, root: Path | None = None) -> dict[str, Path]:
    """
    Resolves explicit files, directories or old manifests against an optional transferred root.
    """

    if selection.suffix == ".json":

        records = manifest_products(read_object(selection))
        products = {}

        for name, record in records.items():

            original = Path(str(record["path"]))

            if root is None:

                products[name] = original
                continue
            anchor = root.name.removesuffix("_cluster_backup")
            suffix = (
                original.parts[original.parts.index(anchor) + 1 :]
                if anchor in original.parts
                else ()
            )
            rebased = root.joinpath(*suffix) if suffix else root / name
            matches = [rebased] if rebased.is_file() else list(root.rglob(name))

            if len(matches) != 1:

                raise ValueError(
                    f"Require one transferred {name} beneath {root}; found {len(matches)}."
                )
            products[name] = matches[0]
        return products
    paths = [selection] if selection.is_file() else list(selection.rglob("*.nc"))
    products = {path.name: path for path in paths}

    if not products or len(products) != len(paths):

        raise ValueError("Select a nonempty product directory with unique NetCDF basenames.")
    return products


def numerical_comparison(
    first: dict[str, Path], second: dict[str, Path], atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Measures decoded variables in bounded slices; coordinates and units must match exactly.
    """

    if first.keys() != second.keys():

        raise ValueError("Local and cluster product inventories differ.")
    failures, reports = [], []

    for name, path in first.items():

        if path.resolve() == second[name].resolve():

            raise ValueError("Both selections resolve to the same file; supply transferred roots.")

        with xr.open_dataset(path) as left, xr.open_dataset(second[name]) as right:

            if (
                not left.coords.equals(right.coords)
                or left.data_vars.keys() != right.data_vars.keys()
            ):

                failures.append(f"{name}: coordinates or variable inventories differ")
                continue

            for key in left.data_vars:

                changed, measured = numerical_variable(
                    left[key], right[key], f"{name}.{key}", atol, rtol
                )
                failures.extend(changed)
                reports.extend(measured)

            if "ewh" in left and {"lat", "lon", "time"}.issubset(left.coords):

                reports.append(grace_trend_report(left, right, name))
    return failures, reports


def numerical_variable(
    first: xr.DataArray, second: xr.DataArray, name: str, atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Reports bounded decoded block errors in the declared variable units.
    """

    if (
        first.dims != second.dims
        or first.shape != second.shape
        or first.attrs.get("units") != second.attrs.get("units")
    ):

        return [f"{name}: dimensions, shapes or units differ"], []
    failures = []
    reports = [f"{name}: units={first.attrs.get('units', 'unspecified')}"]

    for index, (values_a, values_b) in enumerate(
        zip(blocks(first.variable, CHUNK_BYTES), blocks(second.variable, CHUNK_BYTES))
    ):

        changed, measured = compare_values(values_a, values_b, f"{name}.block{index}", atol, rtol)
        failures.extend(changed)
        reports.extend(measured)
    return failures, reports


def grace_trend_report(first: xr.Dataset, second: xr.Dataset, name: str) -> str:
    """
    Shows ocean-mean slopes in native EWH units per year over the shared saved period.
    """

    left, right = grace_ocean_trends(first), grace_ocean_trends(second)
    a, b = float(left.ewh_ocean_trend), float(right.ewh_ocean_trend)
    return (
        f"{name}: ocean EWH trend [2003–2022, 300 km buffer, "
        f"{left.ewh_ocean_trend.attrs['units']}]: "
        f"local={a:.12g}, cluster={b:.12g}, delta={b-a:.9g}"
    )
