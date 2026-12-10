"""
Plans and prepares certified load sweeps for the existing compact numerical worker.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from symbolic_base_models import validate_output_directory

from . import jobs
from .contracts import HistoryPolicy, InputProvenance, ReconstructionSettings, RunInputs, RunSpec
from .histories import prepare_history, prepare_pole_history
from .history_time import product_time_policy
from .inputs import bundled_ensemble, load_inputs
from .leakage import load_ddk_kernel
from .products import payload_digest, runtime_identity
from .response_products import ResponsePreparation, read_prepared_response
from .spectral import FourierGeometry
from .study_collection import CertifiedCollection, read_collection
from .study_execution import study_status, task_spec
from .study_preparation import (
    CoverageInput,
    CoverageRequest,
    ProductPreparation,
    coverage_for_dates,
    plan_coverage,
    prepare_product,
    read_ewh_reference,
    selected_reference,
    verify_coverage,
)
from .study_recipe import (
    Hypothesis,
    LoadStudyRecipe,
    UniformContinentalRecipe,
    expand_hypotheses,
    read_recipe,
)
from .study_records import (
    FileRef,
    LoadStudy,
    StudyStatus,
    atomic_json,
    decode,
    digest,
    file_ref,
    identity,
    mapping,
    owned_path,
    read_json,
    strings,
    study_lock,
    wire,
)
from .verification import verification_scope

__all__ = [
    "CoverageInput",
    "CoverageRequest",
    "plan_coverage",
    "LoadStudyRecipe",
    "LoadStudyPlan",
    "LoadStudy",
    "StudyStatus",
    "CertifiedCollection",
    "read_recipe",
    "read_collection",
    "plan_study",
    "prepare_study",
    "PreparationResources",
    "preparation_session",
    "study_status",
]


@dataclass(frozen=True)
class LoadStudyPlan:
    """
    Reports the entire deterministic inventory and explicit pending source errors without writes.
    """

    recipe_sha256: str
    hypotheses: tuple[Hypothesis, ...]
    task_count: int
    required_sources: tuple[FileRef, ...]
    pending_errors: tuple[dict[str, str], ...]


def recipe_sources(recipe: LoadStudyRecipe) -> tuple[FileRef, ...]:
    """
    Lists every explicitly pinned recipe input without discovering unrelated files.
    """

    sources = [recipe.collection]
    sources.extend(decode(FileRef, value) for value in wire(recipe.sources).values())

    for product in recipe.products:

        sources.extend(
            (
                product.source,
                product.producer_record,
                product.declarations,
                product.ewh_reference.source,
            )
        )

    return tuple(sources)


@dataclass
class PreparationResources:
    """
    Shares small certifications and immutable adaptations within one synchronous operation.
    """

    products: ProductPreparation
    collections: dict[tuple[FileRef, tuple[str, ...] | str], CertifiedCollection] = field(
        default_factory=dict
    )


@contextmanager
def preparation_session(root: Path) -> Iterator[PreparationResources]:
    """
    Bounds sharing lifetime while preserving per-file mutation checks during preparation.
    """

    resources = PreparationResources(ProductPreparation(root.resolve()))

    with verification_scope():

        try:

            yield resources

        finally:

            resources.collections.clear()
            resources.products.prepared.clear()


def certified(
    recipe: LoadStudyRecipe, resources: PreparationResources | None = None
) -> CertifiedCollection:
    """
    Rehashes the pinned collection and requires complete verified producer evidence.
    """

    path = recipe.collection.source(Path.cwd()).path
    key = recipe.collection, recipe.target_ids

    if resources is not None and key in resources.collections:

        return resources.collections[key]

    collection = read_collection(path, None if recipe.target_ids == "all" else recipe.target_ids)

    if resources is not None:

        resources.collections[key] = collection

    return collection


def plan_study(
    recipe: LoadStudyRecipe, resources: PreparationResources | None = None
) -> LoadStudyPlan:
    """
    Expands all hypotheses without writes, preserving pending prerequisites as explicit errors.
    """

    sources = recipe_sources(recipe)
    errors: list[dict[str, str]] = []

    for source in sources:

        try:

            source.source(Path.cwd())

        except (OSError, ValueError) as error:

            errors.append({"field": source.role, "reason": str(error)})

    targets: tuple[tuple[str, str], ...] = ()

    try:

        collection = certified(recipe, resources)
        targets = tuple((item.task_id, item.elastic_reference_id) for item in collection.targets)

    except (OSError, ValueError) as error:

        errors.append({"field": "collection", "reason": str(error)})

        try:

            targets = pending_targets(recipe)

        except (OSError, ValueError, KeyError) as pending:

            errors.append({"field": "inventory", "reason": str(pending)})

    hypotheses = expand_hypotheses(recipe, targets)
    return LoadStudyPlan(
        digest(identity(wire(recipe))),
        hypotheses,
        len(hypotheses),
        sources,
        tuple(errors),
    )


def build_spec(
    recipe: LoadStudyRecipe,
    hypothesis: Hypothesis,
    collection: CertifiedCollection,
    root: Path,
    prepared: tuple[FileRef, FileRef, str, str],
) -> RunSpec:
    """
    Connects explicit original/selected references to existing history and reconstruction policies.
    """

    observation, masks, solid_pole, ocean_pole = prepared
    source_records = recipe.sources
    selection = collection.selection(hypothesis.target_id)
    original = read_ewh_reference(hypothesis.product.ewh_reference, Path.cwd())

    if not set(range(1, recipe.spatial.harmonic_limit + 1)).issubset(
        original.load_potential.degree.values.tolist()
    ):

        raise ValueError("Original EWH conversion reference lacks requested degrees.")
    kernel = (
        source_records.ddk7_kernel
        if hypothesis.product.selector == "filled_mssa"
        else source_records.ddk5_kernel
    )
    sources = (
        source_records.frederikse_csv.source(Path.cwd(), role="frederikse_csv"),
        source_records.pole_c01.source(Path.cwd(), role="pole_c01"),
        kernel.source(Path.cwd(), role="ddk_kernel"),
        observation.source(root, owned=not Path(observation.path).is_absolute()),
        masks.source(root, owned=not Path(masks.path).is_absolute()),
        recipe.collection.source(Path.cwd(), role="alna_collection"),
        hypothesis.product.source.source(Path.cwd(), role="original_observations"),
        hypothesis.product.producer_record.source(Path.cwd(), role="producer_record"),
        hypothesis.product.declarations.source(Path.cwd(), role="producer_declarations"),
        source_records.spatial_geometry.source(Path.cwd(), role="spatial_geometry"),
        *tuple(
            replace(
                item.completion.source(Path(recipe.collection.path).parent, owned=True),
                role=f"alna_completion_{index}",
            )
            for index, item in enumerate(collection.entries)
        ),
    )

    if recipe.history_method != "conservative":

        sources = (*sources, bundled_ensemble())

    lia = hypothesis.lia
    return RunSpec(
        hypothesis.task_id,
        hypothesis.mode,
        RunInputs(
            sources,
            selection,
            original,
            selected_reference(original, selection),
            solid_pole,
            ocean_pole,
        ),
        recipe.convention,
        ReconstructionSettings(
            HistoryPolicy(
                hypothesis.frederikse_canonical,
                lia.start_year,
                lia.end_year,
                lia.amplitude_mm,
                recipe.history_method,
            ),
            product_time_policy(recipe.time, hypothesis.product.selector, hypothesis.mode),
            recipe.spatial,
            recipe.normalization,
            recipe.initial_normalization,
        ),
    )


@verification_scope()
def prepare_study(
    recipe: LoadStudyRecipe,
    root: Path,
    responses: ResponsePreparation | None = None,
    *,
    resources: PreparationResources | None = None,
) -> LoadStudy:
    """
    Publishes owned adaptations, complete coverage checks and existing target-bound manifests.
    """

    root = root.resolve()
    validate_output_directory(root, "load_models")
    plan = plan_study(recipe, resources)

    if plan.pending_errors:

        raise ValueError(f"Pending study dependencies: {plan.pending_errors}.")

    collection = certified(recipe, resources)
    responses = responses or ResponsePreparation(root / "prepared_responses")

    with study_lock(root, "prepare"):

        atomic_json(
            root / "study.json",
            {
                "schema": "study.record/v1",
                "recipe": wire(recipe),
                "recipe_sha256": plan.recipe_sha256,
                "requested_task_ids": [row.task_id for row in plan.hypotheses],
                "scheduler_logs": (
                    mapping(read_json(root / "study.json"))["scheduler_logs"]
                    if (root / "study.json").exists()
                    else []
                ),
            },
        )
        verified: set[tuple[InputProvenance, str]] = set()
        existing = {
            row.task_id: prepared_manifest(root, row, plan.recipe_sha256, verified)
            for row in plan.hypotheses
            if (root / "tasks" / f"{row.task_id}.json").exists()
        }

        if len(existing) == len(plan.hypotheses):

            print(
                f"Reusing {len(existing)} verified prepared tasks: {root}",
                file=sys.stderr,
                flush=True,
            )
            return LoadStudy(root, plan.recipe_sha256, tuple(existing), tuple(existing.values()))

        prepared = prepare_products(
            recipe,
            root,
            {row.product.selector for row in plan.hypotheses if row.task_id not in existing},
            resources,
        )

        preparation = StudyPreparation(recipe, collection, root, responses)
        preparation.reuse_existing(plan.hypotheses, existing)
        manifests = []

        for index, hypothesis in enumerate(plan.hypotheses, start=1):

            manifest = existing.get(hypothesis.task_id)
            manifests.append(
                manifest
                if manifest is not None
                else preparation.prepare(hypothesis, prepared[hypothesis.product.selector])
            )

            if index == 1 or index % 25 == 0 or index == len(plan.hypotheses):

                print(
                    f"Prepared {index}/{len(plan.hypotheses)} tasks: {root}",
                    file=sys.stderr,
                    flush=True,
                )

    study = LoadStudy(
        root,
        plan.recipe_sha256,
        tuple(row.task_id for row in plan.hypotheses),
        tuple(manifests),
    )
    atomic_json(root / "status.json", wire(study_status(root)), replace=True)
    return study


def prepare_products(
    recipe: LoadStudyRecipe,
    root: Path,
    selectors: set[str] | None = None,
    resources: PreparationResources | None = None,
) -> dict[str, tuple[FileRef, FileRef, str, str]]:
    """
    Adapts each selected observation product once for the study.
    """

    prepared: dict[str, tuple[FileRef, FileRef, str, str]] = {}

    for product in recipe.products:

        if selectors is not None and product.selector not in selectors:

            continue

        uniform = isinstance(recipe, UniformContinentalRecipe)
        observation, masks, declaration = (
            resources.products.prepare(product, recipe.spatial, Path.cwd(), uniform)
            if resources is not None
            else prepare_product(product, recipe.spatial, root, Path.cwd(), uniform)
        )

        if declaration.mask_source.sha256 != recipe.sources.spatial_geometry.sha256:

            raise ValueError("Producer mask and study spatial geometry differ.")

        prepared[product.selector] = (
            observation,
            masks,
            declaration.correction_provenance,
            declaration.ocean_pole_correction_provenance,
        )

    return prepared


def preparation_key(hypothesis: Hypothesis) -> str:
    """
    Identifies compatible history geometry and references within one pinned study recipe.
    """

    return digest(
        [
            hypothesis.product.selector,
            hypothesis.mode,
            wire(hypothesis.lia),
            hypothesis.frederikse_canonical,
            hypothesis.elastic_reference_id,
        ]
    )


def coverage_geometry(request: CoverageRequest) -> FourierGeometry:
    """
    Restores already-verified preparation geometry without reconstructing scientific arrays.
    """

    coverage = request.input
    return FourierGeometry(
        coverage.sample_count,
        coverage.time_step_seconds,
        coverage.first_seconds,
        coverage.origin,
        coverage.physical_forward_count,
        coverage.bridge_intervals,
        coverage.physical_bounds_seconds,
    )


@dataclass
class StudyPreparation:
    """
    Retains only small validated specifications and geometry across rheology hypotheses.
    """

    recipe: LoadStudyRecipe
    collection: CertifiedCollection
    root: Path
    responses: ResponsePreparation
    shared: dict[str, tuple[RunSpec, FourierGeometry, CoverageRequest]] = field(
        default_factory=dict
    )

    def reuse_existing(self, hypotheses: tuple[Hypothesis, ...], existing: dict[str, Path]) -> None:
        """
        Retains compatible existing geometry only for settings needed by missing tasks.
        """

        missing_keys = {preparation_key(row) for row in hypotheses if row.task_id not in existing}

        for hypothesis in hypotheses:

            if hypothesis.task_id in existing and preparation_key(hypothesis) in missing_keys:

                self.reuse(hypothesis)

    def reuse(self, hypothesis: Hypothesis) -> None:
        """
        Seeds missing tasks from compatible surviving manifests verified by the preparation owner.
        """

        key = preparation_key(hypothesis)

        if key in self.shared:

            return

        record = mapping(read_json(self.root / "tasks" / f"{hypothesis.task_id}.json"))
        request = decode(CoverageRequest, record["coverage"])
        spec = task_spec(self.root, hypothesis.task_id)
        original_sources = tuple(
            source for source in spec.inputs.sources if source.role != "prepared_response"
        )
        spec = replace(
            spec,
            inputs=replace(spec.inputs, sources=original_sources),
        )
        self.shared[key] = spec, coverage_geometry(request), request

    def prepare(self, hypothesis: Hypothesis, products: tuple[FileRef, FileRef, str, str]) -> Path:
        """
        Reuses history validation only for identical load settings and elastic references.
        """

        key = preparation_key(hypothesis)

        if key not in self.shared:

            spec = build_spec(self.recipe, hypothesis, self.collection, self.root, products)
            geometry, request = prepare_geometry(self.recipe, hypothesis, spec)
            self.shared[key] = spec, geometry, request

        base, geometry, request = self.shared[key]
        spec = replace(
            base,
            task_id=hypothesis.task_id,
            inputs=replace(base.inputs, response=self.collection.selection(hypothesis.target_id)),
        )
        return prepare_task(
            self.recipe,
            hypothesis,
            self.root,
            spec,
            products,
            self.responses,
            (geometry, request),
        )


def prepared_manifest(
    root: Path,
    hypothesis: Hypothesis,
    recipe_sha256: str,
    verified: set[tuple[InputProvenance, str]],
) -> Path:
    """
    Reopens a frozen task without reconstructing its inputs, rejecting altered associations.
    """

    record = mapping(read_json(root / "tasks" / f"{hypothesis.task_id}.json"))

    if record.get("recipe_sha256") != recipe_sha256 or any(
        record.get(name) != value for name, value in wire(hypothesis).items()
    ):

        raise ValueError("Prepared task differs from its pinned hypothesis.")
    spec = task_spec(root, hypothesis.task_id)

    for source in spec.inputs.sources:

        if source.role != "prepared_response":

            continue
        key = source, payload_digest(
            (spec.inputs.response, record["coverage"], spec.settings.spatial.harmonic_limit)
        )

        if key not in verified:

            geometry = coverage_geometry(decode(CoverageRequest, record["coverage"]))
            read_prepared_response(source, spec.inputs.response).validate_grid(
                spec.inputs.response, geometry, spec.settings.spatial.harmonic_limit
            )
            verified.add(key)
    reference = decode(FileRef, record["manifest"])
    return reference.source(root, owned=True).path.parent


def pending_targets(recipe: LoadStudyRecipe) -> tuple[tuple[str, str], ...]:
    """
    Uses explicit producer task records for a pending preview without certifying numerical outputs.
    """

    collection_path = recipe.collection.source(Path.cwd()).path
    record = mapping(read_json(collection_path))
    ids = strings(record["load_target_ids" if recipe.target_ids == "all" else "requested_task_ids"])

    if recipe.target_ids != "all" and not set(recipe.target_ids) <= set(ids):

        raise ValueError("Missing requested targets in the pending collection.")

    result = []

    for task_id in ids:

        if recipe.target_ids != "all" and task_id not in recipe.target_ids:

            continue

        task = mapping(read_json(owned_path(collection_path.parent, f"tasks/{task_id}.json")))
        reference = task["elastic_reference_id"]

        if not isinstance(reference, str):

            raise ValueError("Missing planned reference association.")

        result.append((task_id, reference))

    return tuple(result)


def prepare_geometry(
    recipe: LoadStudyRecipe, hypothesis: Hypothesis, spec: RunSpec
) -> tuple[FourierGeometry, CoverageRequest]:
    """
    Checks shared history and kernel inputs once per load setting and elastic reference.
    """

    inputs, unused_provenance = load_inputs(spec)
    history = prepare_history(spec, inputs)
    prepare_pole_history(inputs, history.axis)
    request = coverage_for_dates(
        inputs.observation,
        recipe.spatial.harmonic_limit,
        spec.settings.time,
        (
            hypothesis.product.source,
            recipe.sources.frederikse_csv,
            recipe.sources.pole_c01,
        ),
    )

    if history.geometry.sample_count != request.input.sample_count:

        raise ValueError("Prepared history differs from coverage planning.")
    kernel = next(source for source in spec.inputs.sources if source.role == "ddk_kernel")
    load_ddk_kernel(kernel, 7 if hypothesis.product.selector == "filled_mssa" else 5)
    return history.geometry, request


def prepare_task(
    recipe: LoadStudyRecipe,
    hypothesis: Hypothesis,
    root: Path,
    spec: RunSpec,
    products: tuple[FileRef, FileRef, str, str],
    responses: ResponsePreparation,
    prepared_geometry: tuple[FourierGeometry, CoverageRequest] | None = None,
) -> Path:
    """
    Verifies actual history constraints and response coverage before freezing a bound task manifest.
    """

    geometry, request = prepared_geometry or prepare_geometry(recipe, hypothesis, spec)
    verify_coverage(spec.inputs.response, request, hypothesis.task_id)
    spec = replace(
        spec,
        inputs=replace(
            spec.inputs,
            sources=(
                *spec.inputs.sources,
                responses.prepare(
                    spec.inputs.response, geometry, spec.settings.spatial.harmonic_limit
                ),
            ),
        ),
    )
    binding = digest({"spec": payload_digest(spec), "runtime": runtime_identity()})
    directory = root / "manifests" / binding

    if directory.exists():

        if tuple(payload_digest(item) for item in jobs.read_manifest(directory)) != (
            payload_digest(spec),
        ):

            raise ValueError("Existing manifest differs from prepared selection.")

    else:

        jobs.write_manifest((spec,), directory)

    manifest_ref = file_ref(directory / "payload.json", root, "manifest")
    record = {
        "schema": "load.study.task/v1",
        **wire(hypothesis),
        "recipe_sha256": digest(identity(wire(recipe))),
        "collection_sha256": recipe.collection.sha256,
        "coverage": wire(request),
        "prepared_sources": [wire(products[0]), wire(products[1])],
        "manifest": wire(manifest_ref),
        "manifest_task_id": spec.task_id,
        "scientific_identity": payload_digest(spec),
    }
    atomic_json(root / "tasks" / f"{hypothesis.task_id}.json", record)
    return directory
