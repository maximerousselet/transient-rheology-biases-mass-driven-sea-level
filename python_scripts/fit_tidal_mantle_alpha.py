"""
Fit mantle alpha locally for all completed postseismic ALNA scenarios.

Preview discovery/constraints with no arguments; --run publishes alpha_fits.csv,
constraint_residuals.csv, and provenance.json. No ALNA integrations are launched.
Default discovery matches the current fit_post_seismic alpha.csv checksum, full scenario
configuration and profile checksums; it never chooses a run merely because it is newest.
The producer's latest.json selects its last successful run, verified against current inputs.
Legacy inventories without that pointer must contain exactly one matching run.
Missing, stale, incomplete or ambiguous runs fail; --alna-run selects an explicit run.
--alpha-input follows custom upstream exports. Runs require the prescribed bounded mantle cutoff.

For each scenario use its recorded reference alpha a0 and signed complex derivative g:
    k(a) = k(a0) + (a-a0)*g,
    a_hat = a0 + sum[g*(observed-k(a0))/sigma**2] / sum[g**2/sigma**2],
    sigma_a = 1/sqrt(sum[g**2/sigma**2]).
The sums include real and imaginary parts of all four complex constraints independently.
Quoted errors are treated as independent 1-sigma errors, without residual rescaling.
This is a first-order estimate, not a nonlinear ALNA optimum. No clipping or alpha prior
is applied; physical-domain violations are flagged. Relaxation parameters, asthenosphere
endpoints and the constraint Earth model are treated as exact.

Constraints are loaded at execution from the published integrated PREM Love-number table.
Mf, Mm and Chandler use full radial integrations and local propagated errors. The 18.6-year
constraint retains the paper's direct k2=0.335-0.024i, errors=(0.030,0.008).
These model-derived constraints exclude unknown covariance and fixed-Earth-model uncertainty.
Use --mode-mask with four increasing-period positions (Mf, Mm, Chandler, 18.6-year):
underscore includes and x excludes. Default ____ includes all four observations; x_x_ selects
Mm and 18.6-year. Annual ALNA output is validated but has no observation and has no mask
position. Selections have distinct output identities and provenance.

Outputs use common_data/data/scripts/alna/tidal_mantle_alpha/<input hash>/ by default.
--output permits another export directory. Existing outputs are refused. Regenerate changed
postseismic outputs first, run the ALNA launcher yourself, then rerun this fitter; input hashes
and the model's own alpha reference prevent silently mixing old and new scientific inputs.
"""

import csv
import hashlib
import json
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from alna.load_study_design import MANTLE_UPPER_TIME_SECONDS
from alna.tidal_constraints import constraint_file, read_constraints
from fit_post_seismic import default_alpha_output
from post_seismic_tidal_end_members import MANTLE_ALPHA_SYMBOL, default_run_root, select_cases
from symbolic_base_models import output_directory, validate_output_directory

DEFAULT_MODE_MASK = "____"


class Scenario(TypedDict):
    """
    Fixed rheology coordinates preserved in both exported tables.
    """

    attenuation: str
    endpoint: str
    Delta_asth: float
    alpha_asth: float


class ConstraintComponent(TypedDict):
    """
    One signed observational component before applying the local alpha shift.
    """

    period_label: str
    part: str
    observed: float
    sigma: float
    reference: float
    derivative: float


class Residual(Scenario, ConstraintComponent):
    """
    One fitted component and its residual in measurement-standard-deviation units.
    """

    fitted: float
    standardized_residual: float


class Estimate(Scenario):
    """
    Local inverse estimate and formal conditional uncertainty for one scenario.
    """

    alpha_reference: float
    alpha_non_asth_fit: float
    alpha_shift: float
    sigma_alpha: float
    alpha_minus_1sigma: float
    alpha_plus_1sigma: float
    chi_squared: float
    degrees_of_freedom: int
    in_physical_domain: bool
    interval_in_physical_domain: bool
    nonlinear_validation_performed: bool


class PublishedRun(BaseModel):
    """
    Producer-owned pointer published only after all scenario outputs are complete.
    """

    run_directory: str
    k2_sha256: str
    plan_sha256: str


class SavedSettings(BaseModel):
    """
    Required run settings, retaining the producer's actual mantle reference value.
    """

    model_config = ConfigDict(allow_inf_nan=False)
    viscosity: str
    mantle_alpha: float
    compute_partials: bool


class SavedCase(BaseModel):
    """
    Scientific coordinates of an expected completed case.
    """

    attenuation: str
    endpoint: str
    alpha: float
    delta: float

    @property
    def key(self) -> tuple[str, str, float]:
        """
        Return the exact scenario coordinates used in the CSV.
        """

        return self.attenuation, self.endpoint, self.delta


class SavedPlan(BaseModel):
    """
    Minimal validated interface shared with the ALNA producer, including legacy runs.
    """

    settings: SavedSettings
    cases: list[SavedCase]
    source_sha256: dict[str, str]
    periods_years: dict[str, float]
    degree: int
    mantle_upper_time_seconds: float
    derivative: str | None


class Sample(BaseModel):
    """
    One signed complex k2 sample and its direct derivative at its recorded alpha.
    """

    model_config = ConfigDict(allow_inf_nan=False)
    attenuation: str
    endpoint: str
    alpha_asth: float
    delta_asth: float = Field(alias="Delta_asth")
    alpha_non_asth: float
    period_label: str
    period_years: float
    k2_real: float
    k2_imag: float
    dk2_dalpha_non_asth_real: float
    dk2_dalpha_non_asth_imag: float

    @property
    def key(self) -> tuple[str, str, float]:
        """
        Return the scenario coordinates without confusing mantle and asthenosphere alpha.
        """

        return self.attenuation, self.endpoint, self.delta_asth


@dataclass(frozen=True)
class Constraint:
    """
    Signed complex estimate and real/imaginary one-sigma errors at one ALNA period.
    """

    period_label: str
    period_years: float
    real: float
    imag: float
    sigma_real: float
    sigma_imag: float
    attribution: str


def constraints() -> list[Constraint]:
    """
    Reproduce all approved observations without treating literature curves as data.
    """

    return [Constraint(**row.model_dump()) for row in read_constraints().constraints]


def selected_constraints(mode_mask: str) -> list[Constraint]:
    """
    Select increasing-period observations with underscore inclusion and x exclusion.
    """

    if len(mode_mask) != 4 or set(mode_mask) - {"_", "x"} or "_" not in mode_mask:

        raise ValueError(
            "Mode mask must contain four characters, each '_' or 'x', and select a mode."
        )

    observations = sorted(constraints(), key=lambda observation: observation.period_years)

    selected = [observation for observation, flag in zip(observations, mode_mask) if flag == "_"]

    return selected


def file_hash(path: Path) -> str:
    """
    Hash exact input bytes rather than timestamps or run-directory names.
    """

    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(root: Path, alpha_input: Path) -> tuple[SavedPlan, list[Sample]]:
    """
    Reject stale upstream associations and incomplete or inconsistent scenario grids.
    """

    plan = SavedPlan.model_validate_json((root / "plan.json").read_text(encoding="utf-8"))
    alpha_hashes = [
        digest for path, digest in plan.source_sha256.items() if Path(path).name == alpha_input.name
    ]

    if file_hash(alpha_input) not in alpha_hashes:

        raise ValueError("ALNA run does not match the current postseismic alpha CSV.")

    if (
        plan.mantle_upper_time_seconds != MANTLE_UPPER_TIME_SECONDS
        or plan.degree != 2
        or not plan.settings.compute_partials
        or plan.derivative != MANTLE_ALPHA_SYMBOL
    ):

        raise ValueError(
            "ALNA run must use the prescribed mantle upper time "
            "and degree-two mantle-alpha derivatives."
        )

    for constraint in constraints():

        if constraint.period_label not in plan.periods_years or not np.isclose(
            plan.periods_years[constraint.period_label], constraint.period_years, rtol=1e-12
        ):

            raise ValueError("ALNA plan does not cover the exact literature constraint periods.")

    for path, digest in plan.source_sha256.items():

        source = Path(path)

        if source.suffix == ".json" and "solid_earth_model_profile_descriptions" in source.parts:

            if not source.exists() or file_hash(source) != digest:

                raise ValueError(f"ALNA profile is missing or has changed: {source}.")

    expected = {
        (case.attenuation, case.endpoint, case.delta): case.alpha
        for case in select_cases(alpha_input, plan.settings.viscosity)
    }

    if (
        len(plan.cases) != len(expected)
        or {case.key: case.alpha for case in plan.cases} != expected
    ):

        raise ValueError("ALNA plan differs from the current endpoint-and-reference grid.")

    with (root / "k2.csv").open(newline="", encoding="utf-8") as stream:

        samples = [Sample.model_validate(row) for row in csv.DictReader(stream)]

    grid = {(case, period) for case in expected for period in plan.periods_years}

    if len(samples) != len(grid) or {(row.key, row.period_label) for row in samples} != grid:

        raise ValueError("ALNA CSV has missing, duplicate or unexpected scenario/period samples.")

    for row in samples:

        if (
            row.alpha_asth != expected[row.key]
            or row.alpha_non_asth != plan.settings.mantle_alpha
            or not np.isclose(row.period_years, plan.periods_years[row.period_label], rtol=1e-12)
        ):

            raise ValueError("CSV parameters or periods disagree with the saved ALNA plan.")

    return plan, samples


def discover_run(alpha_input: Path, explicit: Path | None, inventory: Path | None = None) -> Path:
    """
    Select exactly one valid completed run matching current inputs; never guess by date.
    """

    if explicit is not None:

        read_run(explicit, alpha_input)
        return explicit

    inventory = inventory or default_run_root()
    pointer = inventory / "latest.json"

    if pointer.exists():

        published = PublishedRun.model_validate_json(pointer.read_text(encoding="utf-8"))
        root = inventory / published.run_directory

        if (
            root.resolve().parent != inventory.resolve()
            or file_hash(root / "k2.csv") != published.k2_sha256
            or file_hash(root / "plan.json") != published.plan_sha256
        ):

            raise ValueError("Published ALNA run pointer or checksums are invalid.")

        read_run(root, alpha_input)
        return root

    candidates = []
    rejected = []

    for plan_path in sorted(inventory.glob("*/plan.json")):

        try:

            read_run(plan_path.parent, alpha_input)

        except (ValueError, OSError) as error:

            rejected.append(f"{plan_path.parent.name}: {error}")

        else:

            candidates.append(plan_path.parent)

    if len(candidates) != 1:

        details = "\n".join(str(path) for path in candidates) or "\n".join(rejected)
        raise ValueError(
            f"Expected one matching completed ALNA run; found {len(candidates)}. "
            f"Run post_seismic_tidal_end_members.py --run yourself if needed, "
            f"or select --alna-run explicitly.\n{details}"
        )

    return candidates[0]


def constraint_rows(
    samples: list[Sample], observations: list[Constraint]
) -> list[ConstraintComponent]:
    """
    Associate each signed observation with its matching model sample and derivative.
    """

    by_period = {sample.period_label: sample for sample in samples}
    rows: list[ConstraintComponent] = []

    for constraint in observations:

        sample = by_period[constraint.period_label]

        if not np.isclose(sample.period_years, constraint.period_years, rtol=1e-12):

            raise ValueError("ALNA period does not match the literature constraint.")

        for part in ("real", "imag"):

            rows.append(
                {
                    "period_label": constraint.period_label,
                    "part": part,
                    "observed": getattr(constraint, part),
                    "sigma": getattr(constraint, "sigma_" + part),
                    "reference": getattr(sample, "k2_" + part),
                    "derivative": getattr(sample, "dk2_dalpha_non_asth_" + part),
                }
            )

    return rows


def fit_case(
    samples: list[Sample], observations: list[Constraint]
) -> tuple[Estimate, list[Residual]]:
    """
    Solve the one-parameter local weighted fit with propagated observational covariance.
    """

    rows = constraint_rows(samples, observations)
    slopes = np.asarray([float(row["derivative"]) / float(row["sigma"]) for row in rows])
    residuals = np.asarray(
        [(float(row["observed"]) - float(row["reference"])) / float(row["sigma"]) for row in rows]
    )
    information = float(slopes @ slopes)

    if not np.isfinite(information) or information <= 0:

        raise ValueError("No identifiable mantle-alpha sensitivity.")

    shift = float(slopes @ residuals / information)
    sigma = float(1 / np.sqrt(information))
    reference = samples[0].alpha_non_asth

    if any(
        sample.alpha_non_asth != reference or sample.key != samples[0].key for sample in samples
    ):

        raise ValueError("One fit cannot mix reference alphas or rheology scenarios.")

    estimate = reference + shift
    key: Scenario = {
        "attenuation": samples[0].attenuation,
        "endpoint": samples[0].endpoint,
        "Delta_asth": samples[0].delta_asth,
        "alpha_asth": samples[0].alpha_asth,
    }

    exported = []

    for row in rows:

        fitted = row["reference"] + shift * row["derivative"]
        exported.append(
            Residual(
                **key,
                **row,
                fitted=fitted,
                standardized_residual=(row["observed"] - fitted) / row["sigma"],
            )
        )

    result: Estimate = {
        **key,
        "alpha_reference": reference,
        "alpha_non_asth_fit": estimate,
        "alpha_shift": shift,
        "sigma_alpha": sigma,
        "alpha_minus_1sigma": estimate - sigma,
        "alpha_plus_1sigma": estimate + sigma,
        "chi_squared": float(np.sum((residuals - shift * slopes) ** 2)),
        "degrees_of_freedom": len(rows) - 1,
        "in_physical_domain": 0 < estimate < 1,
        "interval_in_physical_domain": 0 < estimate - sigma and estimate + sigma < 1,
        "nonlinear_validation_performed": False,
    }
    return result, exported


def write_table(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """
    Write named columns retaining full numerical precision.
    """

    with path.open("w", newline="", encoding="utf-8") as stream:

        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def input_files(source: Path, alpha_input: Path) -> list[Path]:
    """
    Include the current upstream fitting-window provenance when it is available.
    """

    paths = [
        source / "plan.json",
        source / "k2.csv",
        alpha_input,
        Path(__file__),
        constraint_file(),
        constraint_file().parent / "provenance.json",
    ]
    provenance = alpha_input.parent / "provenance.json"

    if provenance.exists():

        paths.append(provenance)

    return paths


def publish(
    root: Path,
    source: Path,
    alpha_input: Path,
    samples: list[Sample],
    observations: list[Constraint],
) -> None:
    """
    Publish local estimates with their complete constraint residuals and input pins.
    """

    results = []
    residuals: list[Residual] = []

    for key in dict.fromkeys(sample.key for sample in samples):

        result, rows = fit_case([sample for sample in samples if sample.key == key], observations)
        results.append(result)
        residuals.extend(rows)

    validate_output_directory(root, "alna", kind="data")
    root.mkdir(parents=True, exist_ok=False)
    write_table(root / "alpha_fits.csv", results)
    write_table(root / "constraint_residuals.csv", residuals)
    mode_order = [
        item.period_label for item in sorted(constraints(), key=lambda item: item.period_years)
    ]
    selected_modes = {item.period_label for item in observations}
    provenance = {
        "input_sha256": {
            str(path.resolve()): file_hash(path) for path in input_files(source, alpha_input)
        },
        "mode_mask": "".join("_" if label in selected_modes else "x" for label in mode_order),
        "mode_order": mode_order,
        "constraints": [asdict(constraint) for constraint in observations],
        "method": "First-order weighted least squares with independent known 1-sigma errors.",
        "uncertainty_limits": "No shared covariance, conversion, or rheology uncertainty included.",
    }
    provenance["products_sha256"] = {
        name: file_hash(root / name) for name in ("alpha_fits.csv", "constraint_residuals.csv")
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {root / 'alpha_fits.csv'}")


def default_fit_output(source: Path, alpha_input: Path, mode_mask: str) -> Path:
    """
    Identify inverse results by exact current inputs and the selected observation mask.
    """

    identity = hashlib.sha256(
        json.dumps(
            {
                "input_sha256": {
                    str(path.resolve()): file_hash(path)
                    for path in input_files(source, alpha_input)
                },
                "mode_mask": mode_mask,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    return output_directory("alna", usage="scripts") / "tidal_mantle_alpha" / identity


def main() -> None:
    """
    Discover matching upstream results automatically and publish only with --run.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-input", type=Path)
    parser.add_argument("--alna-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--mode-mask",
        default=DEFAULT_MODE_MASK,
        help=(
            "Four positions ordered Mf, Mm, Chandler, 18.6-year: "
            "'_' includes and 'x' excludes; default ____. "
            "All four observations are included by default."
        ),
    )
    options = parser.parse_args()

    try:

        observations = selected_constraints(options.mode_mask)

    except ValueError as error:

        parser.error(str(error))

    alpha_input = options.alpha_input or default_alpha_output()
    source = discover_run(alpha_input, options.alna_run)
    _, samples = read_run(source, alpha_input)
    root = options.output or default_fit_output(source, alpha_input, options.mode_mask)
    print(f"Matched ALNA run: {source}\nScenarios: {len({sample.key for sample in samples})}")
    print(
        f"Mode mask: {options.mode_mask}; selected: "
        f"{', '.join(item.period_label for item in observations)}"
    )
    print(json.dumps([asdict(constraint) for constraint in observations], indent=2))
    print(f"Output: {root}")

    if options.run:

        publish(root, source, alpha_input, samples, observations)


if __name__ == "__main__":

    main()
