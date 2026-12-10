"""
Reads completed transferred scalar studies and computes conditional sensitivity distributions.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import xarray as xr

from .contracts import CompactRunResult, OceanMeanTrendResult
from .figure_products import buffered_ocean, map_trends
from .ocean_trends import validate_ocean_trends
from .products import digest_file, payload_digest, read_payload, verify_publication_association
from .study_collection import read_collection
from .study_records import Json, canonical, digest, identity, mapping, read_json, strings

__all__ = [
    "completed_product",
    "rheology_family",
    "scalar_axes",
    "scalar_ensemble",
    "conditional_spread",
    "scalar_stage_trends",
    "matched_spatial_experiment",
    "write_manuscript_dataset",
    "read_manuscript_dataset",
    "validate_ensemble_recipes",
    "mean_domain",
    "control_recipe_identity",
    "select_manuscript_solutions",
    "require_native_task",
]

STAGES = (
    "correctionless_load",
    "after_pole_tide_load",
    "after_reestimation_load",
    "after_degree_one_load",
    "after_leakage_correction_load",
)


def require_native_task(root: Path, task: str) -> None:
    """
    Rejects artificial uniform reference inputs to ordinary manuscript figures.
    """

    record = mapping(read_json(root / "tasks" / f"{task}.json"))

    if mapping(record["product"])["selector"] == "uniform_ddk5":

        raise ValueError("Ordinary manuscript figures exclude artificial UNIFORM solutions.")


def select_manuscript_solutions(ensemble: xr.Dataset, uniform: bool = False) -> xr.Dataset:
    """
    Splits native and artificial solutions by product identity, retaining source provenance.
    """

    selected = ensemble.where((ensemble.product == "uniform_ddk5") == uniform, drop=True)

    if not selected.sizes["sample"]:

        raise ValueError("No samples match the requested manuscript solution selection.")

    selected.attrs = {
        **ensemble.attrs,
        "source_requested": ensemble.attrs.get("requested", ensemble.sizes["sample"]),
        "source_completed": ensemble.attrs.get(
            "completed", int(np.isfinite(ensemble.trend).all("stage").sum())
        ),
        "requested": selected.sizes["sample"],
        "completed": int(np.isfinite(selected.trend).all("stage").sum()),
        "solution_selection": "uniform_ddk5 only" if uniform else "exclude uniform_ddk5",
    }
    return selected


def write_manuscript_dataset(dataset: xr.Dataset, destination: Path) -> None:
    """
    Preserves scientific axis names in metadata while using portable NetCDF variable aliases.
    """

    renames = {}

    for index, name in enumerate(dataset.variables):

        if not isinstance(name, str):

            raise ValueError("Manuscript dataset variable names must be strings.")

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):

            alias = f"manuscript_coordinate_{index}"

            while alias in dataset.variables or alias in renames.values():

                alias += "_"

            renames[name] = alias

    stored = dataset.rename(renames).copy(deep=False)

    for name, alias in renames.items():

        stored[alias].attrs = {**stored[alias].attrs, "manuscript_scientific_name": name}

    stored.to_netcdf(destination)


def read_manuscript_dataset(source: Path) -> xr.Dataset:
    """
    Restores exact scientific variable/coordinate names from the portable manuscript NetCDF.
    """

    with xr.open_dataset(source) as stored:

        result = stored.load()

    renames = {
        name: str(variable.attrs["manuscript_scientific_name"])
        for name, variable in result.variables.items()
        if "manuscript_scientific_name" in variable.attrs
    }

    for name in renames:

        result[name].attrs.pop("manuscript_scientific_name")

    return result.rename(renames)


def scalar_stage_trends(result: CompactRunResult | OceanMeanTrendResult) -> np.ndarray:
    """
    Reduces compact reference stages on the buffered ocean or reads saved scalar stages.
    """

    if isinstance(result, OceanMeanTrendResult):

        return np.array([float(result.trends[name].sel(period="contemporary")) for name in STAGES])

    masks = result.payload.masks
    ocean = masks.get("ocean_buffered")

    if ocean is None:

        ocean = buffered_ocean(result, masks.ocean, 300)

    weights = np.where(ocean.values, masks.area.values, 0.0)
    weights /= weights.sum()
    trends = map_trends(result, result.payload)
    return np.array(
        [
            float(np.sum(trends[name].values * weights, dtype=np.float64))
            for name in ("history", "pole_tide", "reestimation", "degree_one", "leakage")
        ]
    )


def mean_domain(result: CompactRunResult | OceanMeanTrendResult) -> tuple[str, float]:
    """
    Identifies the actual buffered geographic ocean and native area independently of nominal labels.
    """

    if isinstance(result, OceanMeanTrendResult):

        return result.ocean_mask_sha256, result.ocean_area_m2

    masks = result.payload.masks
    ocean = masks.get("ocean_buffered")

    if ocean is None:

        ocean = buffered_ocean(result, masks.ocean, 300)

    return (
        hashlib.sha256(np.ascontiguousarray(ocean.values).tobytes()).hexdigest(),
        float(np.where(ocean.values, masks.area.values, 0.0).sum()),
    )


def completed_product(
    root: Path, task: str
) -> tuple[CompactRunResult | OceanMeanTrendResult, Path]:
    """
    Verifies immutable winning-attempt evidence and payload bytes without following old input paths.
    """

    completion = mapping(read_json(root / "completions" / f"{task}.json"))
    attempt = (root / "attempts" / task / str(completion["attempt_id"])).resolve()
    product = (root / str(completion["result"])).resolve()

    if completion["task_id"] != task or not product.is_relative_to(attempt / "result"):

        raise ValueError("Saved product is outside its owning task attempt.")

    if completion != mapping(read_json(attempt / "completion.json")):

        raise ValueError("Saved completion differs from its attempt evidence.")

    marker = mapping(read_json(product / "complete.json"))

    if marker["checksums_sha256"] != digest_file(product / "checksums.json"):

        raise ValueError("Saved inventory checksum differs from its completion marker.")

    result = read_payload(product)

    if not isinstance(result, (CompactRunResult, OceanMeanTrendResult)):

        raise ValueError("Require compact fields or buffered-ocean scalar trends.")

    if (
        result.spec.scientific.task_id != task
        or marker["spec_sha256"] != payload_digest(result.spec)
        or completion["scientific_identity"] != payload_digest(result.spec.scientific)
    ):

        raise ValueError("Saved scientific identity differs from its completion evidence.")

    verify_publication_association(
        completion, marker, result.spec.scientific, isinstance(result, OceanMeanTrendResult)
    )
    return result, attempt


def rheology_family(task: dict[str, Json]) -> str:
    """
    Uses physical component flags rather than parsing model labels.
    """

    flags = mapping(task["components"])
    viscous, transient = flags["viscous_component"], flags["transient_component"]

    if not isinstance(viscous, bool) or not isinstance(transient, bool):

        raise ValueError("Rheology component flags must be booleans.")

    return (("Elastic", "Transient"), ("Maxwell", "Combined"))[int(viscous)][int(transient)]


def scalar_axes(task: dict[str, Json], target: dict[str, Json]) -> dict[str, str]:
    """
    Retains exact profile identities, physical parameters and load choices as conditional axes.
    """

    profiles = mapping(target["profiles"])
    axes = {
        "family": rheology_family(target),
        "product": str(mapping(task["product"])["selector"]),
        "mode": str(task["mode"]),
        "history": str(task["frederikse_canonical"]),
        "lia": str(mapping(task["lia"])["enabled"]),
        **{f"profile:{key}": str(mapping(value)["sha256"]) for key, value in profiles.items()},
    }
    parameters = target["parameters"]

    if not isinstance(parameters, list):

        raise ValueError("ALNA parameters must be a list.")

    for parameter in parameters:

        item = mapping(parameter)
        axes[str(item["symbol"])] = canonical(item["value"]).decode()
    return axes


def scalar_ensemble(studies: tuple[Path, ...], producer: Path) -> xr.Dataset:
    """
    Joins pinned load/ALNA tasks, retaining absent cells as NaN and every original parameter axis.
    """

    validate_ensemble_recipes(studies)
    collection = read_collection(producer / "collection.json")
    records = []
    settings: list[dict[str, str]] = []
    identifiers = []
    domains: set[tuple[str, float]] = set()

    for root in studies:

        study = mapping(read_json(root / "study.json"))

        for task_id in strings(study["requested_task_ids"]):

            task = mapping(read_json(root / "tasks" / f"{task_id}.json"))

            if (
                task["target_id"] not in {entry.task_id for entry in collection.entries}
                or task["collection_sha256"] != collection.collection.sha256
                or task["recipe_sha256"] != study["recipe_sha256"]
            ):

                raise ValueError(
                    "Load task is not bound to the selected certified ALNA collection."
                )

            values = np.full(len(STAGES), np.nan)

            if (root / "completions" / f"{task_id}.json").exists():

                result, unused_attempt = completed_product(root, task_id)

                if not isinstance(result, OceanMeanTrendResult):

                    raise ValueError("Scalar ensemble requires scalar producer exports.")

                validate_ocean_trends(result)
                domains.add((result.ocean_mask_sha256, result.ocean_area_m2))

                if task["scientific_identity"] != payload_digest(result.spec.scientific):

                    raise ValueError("Scalar task differs from the completed scientific identity.")

                if not result.normalization.converged:

                    raise ValueError(f"Unconverged scalar task: {task_id}.")

                values = np.array(
                    [float(result.trends[name].sel(period="contemporary")) for name in STAGES]
                )

            identifiers.append(f"{root.name}/{task_id}")
            settings.append(
                {
                    **scalar_axes(
                        task, mapping(read_json(producer / "tasks" / f"{task['target_id']}.json"))
                    ),
                    "spatial_hypothesis": (
                        "uniform_continents/v1"
                        if mapping(task["product"])["selector"] == "uniform_ddk5"
                        else str(mapping(study["recipe"]).get("spatial_hypothesis", "native"))
                    ),
                }
            )
            records.append(values)

    if not records or len(identifiers) != len(set(identifiers)):

        raise ValueError("Require nonempty distinct frozen study tasks.")

    if len(domains) != 1:

        raise ValueError(
            "Scalar ensembles require completed products on one common buffered ocean."
        )

    axes_names = sorted(set().union(*(item.keys() for item in settings)))
    result = xr.Dataset(
        {"trend": (("sample", "stage"), np.stack(records), {"units": "mm yr-1"})},
        coords={
            "sample": identifiers,
            "stage": list(STAGES),
            **{
                name: ("sample", [item.get(name, "absent") for item in settings])
                for name in axes_names
            },
        },
        attrs={
            "requested": len(records),
            "completed": int(np.isfinite(np.stack(records)).all(axis=1).sum()),
            "producer": str(producer),
            "studies": [str(root) for root in studies],
            "control_recipe_identities": sorted(
                control_recipe_identity(mapping(read_json(root / "study.json"))["recipe"])
                for root in studies
            ),
            "mean_domain": "Producer 300 km buffered geographic ocean; area weighted",
            "ocean_mask_sha256": next(iter(domains))[0],
            "ocean_area_m2": next(iter(domains))[1],
        },
    )
    return result


def validate_ensemble_recipes(studies: tuple[Path, ...]) -> None:
    """
    Rejects mixed unplotted policies and different revisions of the same named GRACE product.
    """

    recipes = [mapping(mapping(read_json(root / "study.json"))["recipe"]) for root in studies]
    variable_axes = {
        "study",
        "collection",
        "target_ids",
        "products",
        "product_modes",
        "frederikse",
        "lia",
        "spatial_hypothesis",
    }

    if (
        len(
            {
                digest(
                    identity(
                        {key: value for key, value in recipe.items() if key not in variable_axes}
                    )
                )
                for recipe in recipes
            }
        )
        != 1
    ):

        raise ValueError(
            "Scalar ensembles require identical fixed numerical and processing policies."
        )

    products: dict[str, str] = {}

    for recipe in recipes:

        entries = recipe["products"]

        if not isinstance(entries, list):

            raise ValueError("Study products must be an explicit inventory.")

        for entry in entries:

            product = mapping(entry)
            selector = str(product["selector"])
            product_identity = digest(identity(product))

            if selector in products and products[selector] != product_identity:

                raise ValueError("A named ensemble GRACE product cannot mix source revisions.")

            products[selector] = product_identity


def control_recipe_identity(value: Json) -> str:
    """
    Matches artificial uniform solutions to their pinned CSR controls, retaining other policies.
    """

    recipe = {
        key: item
        for key, item in mapping(value).items()
        if key not in ("study", "spatial_hypothesis")
    }

    for key, selector in (("products", "selector"), ("product_modes", "product")):

        entries = recipe.get(key)

        if isinstance(entries, list):

            recipe[key] = [
                {
                    **mapping(entry),
                    selector: (
                        "csr_ddk5"
                        if mapping(entry)[selector] == "uniform_ddk5"
                        else mapping(entry)[selector]
                    ),
                }
                for entry in entries
            ]

    return digest(identity(recipe))


def matched_spatial_experiment(reference: xr.Dataset, uniform: xr.Dataset) -> xr.Dataset:
    """
    Requires identical control recipes and complete one-to-one cells for spatial comparisons.
    """

    if (
        tuple(np.atleast_1d(reference.attrs["control_recipe_identities"]))
        != tuple(np.atleast_1d(uniform.attrs["control_recipe_identities"]))
        or not reference.stage.identical(uniform.stage)
        or set(reference.spatial_hypothesis.values) != {"native"}
        or set(uniform.spatial_hypothesis.values) != {"uniform_continents/v1"}
    ):

        raise ValueError(
            "Spatial experiments must change only the declared continental hypothesis."
        )

    axes = sorted(
        str(name)
        for name in reference.coords
        if name not in ("sample", "stage", "spatial_hypothesis")
    )
    controls = [
        tuple(str(reference[name].values[index]) for name in axes)
        for index in range(reference.sizes["sample"])
    ]
    experiments = {
        tuple(
            (
                "csr_ddk5"
                if name == "product" and str(uniform[name].values[index]) == "uniform_ddk5"
                else str(uniform[name].values[index])
            )
            for name in axes
        ): index
        for index in range(uniform.sizes["sample"])
    }

    if (
        len(set(controls)) != len(controls)
        or len(experiments) != uniform.sizes["sample"]
        or set(controls) != set(experiments)
    ):

        raise ValueError(
            "Spatial experiment cells must be complete, unique and matched one-to-one."
        )

    values = uniform.trend.values[[experiments[key] for key in controls]]

    if not np.isfinite(reference.trend.values).all() or not np.isfinite(values).all():

        raise ValueError("Spatial comparison requires every selected task to be completed.")

    return xr.Dataset({"reference": reference.trend, "uniform": (("sample", "stage"), values)})


def conditional_spread(ensemble: xr.Dataset, axis: str) -> np.ndarray:
    """
    Computes population standard deviations only for complete pinned conditional groups.
    """

    names = [name for name in ensemble.coords if name not in ("sample", "stage", axis)]
    groups: dict[tuple[str, ...], list[int]] = {}

    for index in range(ensemble.sizes["sample"]):

        key = tuple(str(ensemble[name].values[index]) for name in names)
        groups.setdefault(key, []).append(index)

    spreads = []
    values = ensemble.trend.sel(stage=STAGES[-1]).values

    for indices in groups.values():

        levels = ensemble[axis].values[indices]

        if len(levels) != len(set(levels)):

            raise ValueError("Conditional group contains duplicate scientific parameter cells.")

        if len(indices) > 1 and np.isfinite(values[indices]).all():

            spreads.append(float(np.std(values[indices], ddof=0)))

    return np.asarray(spreads)
