"""
Plan or run sixteen degree-two ALNA cases selected from fit_post_seismic's alpha.csv.

Without --run, print the complete plan without creating files or integrating. With --run,
compute the sixteen cases with at most twelve local worker processes. Save native ALNA models,
k2.csv, and plan.json beneath
common_data/data/scripts/alna/post_seismic_tidal_end_members/<plan hash>/ by default.
Existing output directories are refused, including incomplete runs; --output selects a new
export directory. Successful default runs atomically update the inventory's latest.json pointer.
No correction-table files or scheduler jobs are generated.

Each invocation reads the upstream producer's current default alpha.csv and pins its bytes;
changed fitting windows propagate after rerunning fit_post_seismic. No integration is automatic.
The CSV's smallest/largest alpha for each attenuation profile and selected viscosity geometry
are applied uniformly to the selected transient layer. All exported source scenarios and Q_mu
layers participate; uncertainty bars are not added to the extrema. Source rows are retained
in the plan. PREM elasticity and each full attenuation profile are preserved. Corrected producer
rows set the transient layer to the full softest Q layer;
legacy rows retain the selected viscosity profile's asthenosphere bounds.
The default Cartesian grid uses paper Delta_asth=3.4, 5 and 15 for both alpha endpoints,
divided by the producer's thickness scale for corrected rows. Boulze and corrected Klein
reference cases additionally retain their own paired alpha and Delta for each Q profile.
Maxwell geometry is preserved.
Default models use VM7 with asthenosphere viscosity 3e19 Pa s and mantle alpha=0.15.
The CLI exposes remaining rheology settings; the mantle uses bounded attenuation with
tau_h=100,000 Julian years.
The bounded asthenosphere uses the same tau_0=1 second convention as fit_post_seismic.
ALNA's structure and integration defaults, including its dynamic term, are preserved.

Five periods: Mf=13.66 d, Mm=27.55 d, annual=1 yr, Chandler=433.7 d, and 18.6 yr.
The tidal constraints use Mf, Mm, Chandler and 18.6 years; the annual response is also retained.
Chandler uses 433.7 days. A year is 365.25 days.

By default compute the direct derivative d(k2)/d(alpha_non_asth), evaluated at 0.15;
this is not a logarithmic derivative. --no-compute-partials disables it. k2.csv stores native
signed real/imaginary tidal potential Love numbers and their derivatives, not magnitudes or
elastic-subtracted values. Native ALNA JSON also retains the full Love-number tensors.
"""

import csv
import hashlib
import json
from argparse import ArgumentParser, BooleanOptionalAction
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

import numpy as np

from alna import (
    SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH,
    ComponentParameters,
    SolidEarthModelDescription,
    SolidEarthNumericalModel,
    SolidEarthParameters,
)
from alna.load_study_design import MANTLE_UPPER_TIME_SECONDS
from alna.parameters import SolidEarthModelParameters
from fit_post_seismic import default_alpha_output, verify_alpha_output
from symbolic_base_models import (
    EARTH_RADIUS,
    BoundaryCondition,
    Direction,
    SolidEarthModelPart,
    output_directory,
    validate_output_directory,
)

DELTAS = (3.4, 5.0, 15.0)
MANTLE_ALPHA_SYMBOL = r"\alpha^{NON-ASTH-MANTLE_0}"
PERIODS = {
    "Mf": 13.66 / 365.25,
    "Mm": 27.55 / 365.25,
    "annual": 1.0,
    "Chandler": 433.7 / 365.25,
    "18.6-year": 18.6,
}


@dataclass(frozen=True)
class Settings:
    """
    Explicit rheology choices shared by all cases, with SI viscosity.
    """

    viscosity: str
    mantle_alpha: float
    workers: int
    asthenosphere_viscosity: float
    compute_partials: bool


@dataclass(frozen=True)
class Case:
    """
    One attenuation profile, CSV endpoint and Delta, with all tied alpha source rows.
    """

    attenuation: str
    endpoint: str
    alpha: float
    delta: float
    sources: list[dict[str, str]]

    @property
    def name(self) -> str:
        """
        Return a stable native model name within this run's private directory.
        """

        return f"{self.attenuation}-{self.endpoint}-Delta-{self.delta:g}"


def select_cases(path: Path, viscosity: str) -> list[Case]:
    """
    Select endpoint grids and paired published references without rounding or averaging.
    """

    verify_alpha_output(path)

    with path.open(newline="", encoding="utf-8") as stream:

        reader = csv.DictReader(stream)
        required = {
            "attenuation_profile",
            "viscosity_profile",
            "model",
            "alpha",
            "Q_mu",
            "Delta",
            "depth_top_km",
            "depth_bottom_km",
        }

        if not required.issubset(reader.fieldnames or []):

            raise ValueError("Input must be the depth-resolved alpha.csv from fit_post_seismic.")

        rows = list(reader)

    cases = []

    for attenuation in ("PREM", "Resovsky"):

        selected = [
            row
            for row in rows
            if row["attenuation_profile"] == attenuation and row["viscosity_profile"] == viscosity
        ]

        if not selected:

            raise ValueError(f"No {attenuation}/{viscosity} rows in alpha input.")

        values = [float(row["alpha"]) for row in selected]

        if not all(np.isfinite(value) and 0 < value < 1 for value in values):

            raise ValueError("CSV alpha values must be finite and strictly between zero and one.")

        scales = {float(row.get("thickness_scale", "1")) for row in selected}

        if len(scales) != 1 or not all(np.isfinite(scale) and scale > 0 for scale in scales):

            raise ValueError("Source rows must share one finite positive thickness scale.")

        scale = scales.pop()

        for endpoint, value in (("min", min(values)), ("max", max(values))):

            for delta in DELTAS:

                cases.append(
                    Case(
                        attenuation,
                        endpoint,
                        value,
                        delta / scale,
                        [row for row in selected if float(row["alpha"]) == value],
                    )
                )

        cases.extend(reference_cases(selected, attenuation))

    return cases


def reference_cases(rows: list[dict[str, str]], attenuation: str) -> list[Case]:
    """
    Retain each published reference's paired alpha and Delta from its softest source layer.
    """

    cases = []

    for model, label in (
        ("Reference", "reference_boulze"),
        ("Two-Kelvin-Voigt reference", "reference_klein"),
    ):

        references = [row for row in rows if row["model"] == model]

        if references:

            row = min(references, key=lambda item: float(item["Q_mu"]))
            cases.append(Case(attenuation, label, float(row["alpha"]), float(row["Delta"]), [row]))

    return cases


def load_profile(name: str, component: str) -> SolidEarthModelDescription:
    """
    Load a versioned profile using ALNA's existing reader.
    """

    return SolidEarthModelDescription(
        name=name, path=SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH / component
    )


def asthenosphere_bounds(profile: SolidEarthModelDescription) -> tuple[float, float]:
    """
    Require one named asthenosphere and return its dimensional radii in metres.
    """

    indices = [
        index
        for index, name in enumerate(profile.layer_names)
        if "ASTHENOSPHERE" in name.upper() and "NON" not in name.upper()
    ]

    if len(indices) != 1:

        raise ValueError("The viscosity profile must identify exactly one asthenosphere layer.")

    index = indices[0]
    return float(profile.r_limits[index]), float(profile.r_limits[index + 1])


def build_model(case: Case, settings: Settings) -> SolidEarthNumericalModel:
    """
    Compose ALNA profiles and set physical coefficients before symbolic preprocessing.
    """

    viscous = load_profile(settings.viscosity, "viscous")
    lower, upper = asthenosphere_bounds(viscous)

    if all(row.get("layer_selection") == "full_softest_q_layer" for row in case.sources):

        bounds = {
            (float(row["depth_top_km"]), float(row["depth_bottom_km"])) for row in case.sources
        }

        if len(bounds) != 1:

            raise ValueError("A corrected case must identify one full softest Q layer.")

        top, bottom = bounds.pop()
        lower, upper = EARTH_RADIUS - 1000 * bottom, EARTH_RADIUS - 1000 * top
    transient = load_profile("unif_asth_non_asth", "transient")
    transient.r_limits[1:3] = [lower, upper]
    transient.polynomials[r"\alpha"] = [[settings.mantle_alpha], [case.alpha], [1.0]]
    transient.polynomials[r"\Delta"] = [[0.0], [case.delta], [0.0]]
    transient.polynomials[r"\tau_h"] = [[MANTLE_UPPER_TIME_SECONDS], [0.0], [0.0]]

    for index, name in enumerate(viscous.layer_names):

        if "ASTHENOSPHERE" in name and "NON" not in name:

            viscous.polynomials[r"\eta_m"][index] = [settings.asthenosphere_viscosity]

    parameters = SolidEarthParameters(
        model=SolidEarthModelParameters(
            component_parameters=ComponentParameters(
                transient_component=True,
                viscous_component=True,
                use_adimensionalization_tau_0=False,
            )
        ),
        compute_partials=settings.compute_partials,
    )
    model = load_profile("PREM", "elastic").generate_solid_earth_numerical_model(
        name=case.name,
        solid_earth_parameters=parameters,
    )
    profiles = {
        "attenuation": load_profile(case.attenuation, "attenuation"),
        "transient": transient,
        "viscous": viscous,
    }

    for component in SolidEarthModelPart:

        if component != SolidEarthModelPart.ELASTIC:

            model.merge(profiles[component.value], name=component.value)

    model.name = case.name
    return model


def default_run_root() -> Path:
    """
    Return the canonical run inventory used by this producer and the tidal fitter.
    """

    return output_directory("alna", usage="scripts") / "post_seismic_tidal_end_members"


def make_plan(input_path: Path, cases: list[Case], settings: Settings) -> str:
    """
    Pin input bytes, versioned profiles, periods and the complete shared configuration.
    """

    paths = [Path(__file__).resolve(), input_path.resolve()] + [
        SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH / component / f"{name}.json"
        for component, name in (
            ("elastic", "PREM"),
            ("attenuation", "PREM"),
            ("attenuation", "Resovsky"),
            ("viscous", settings.viscosity),
            ("transient", "unif_asth_non_asth"),
        )
    ]
    upstream_provenance = input_path.parent / "provenance.json"

    if upstream_provenance.exists():

        paths.append(upstream_provenance)

    plan = {
        "settings": asdict(settings),
        "degree": 2,
        "periods_years": PERIODS,
        "cases": [asdict(case) for case in cases],
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
        "alna_defaults": SolidEarthParameters().model_dump(mode="json"),
        "reference_time_s": 1,
        "mantle_delta": 0,
        "mantle_upper_time_seconds": MANTLE_UPPER_TIME_SECONDS,
        "derivative": MANTLE_ALPHA_SYMBOL if settings.compute_partials else None,
        "interpretation": (
            "Scaled endpoint grids plus Boulze and corrected Klein references at their own Delta."
        ),
    }
    return json.dumps(plan, indent=2, sort_keys=True) + "\n"


def result_rows(
    model: SolidEarthNumericalModel, case: Case, settings: Settings
) -> list[dict[str, str | float]]:
    """
    Extract signed tidal k2 and its direct mantle-alpha derivative from native tensors.
    """

    rows: list[dict[str, str | float]] = []
    boundary = BoundaryCondition.POTENTIAL.value
    direction = Direction.POTENTIAL.value

    for index, (label, period) in enumerate(PERIODS.items()):

        row: dict[str, str | float] = {
            "attenuation": case.attenuation,
            "endpoint": case.endpoint,
            "alpha_asth": case.alpha,
            "Delta_asth": case.delta,
            "alpha_non_asth": settings.mantle_alpha,
            "period_label": label,
            "period_years": period,
        }

        for part in ("real", "imag"):

            row[f"k2_{part}"] = float(model.love_numbers[part][2][index, boundary, direction])

            if settings.compute_partials:

                row[f"dk2_dalpha_non_asth_{part}"] = float(
                    model.love_number_partials[part][MANTLE_ALPHA_SYMBOL][2][
                        index, boundary, direction
                    ]
                )

        rows.append(row)

    if not all(
        np.isfinite(value) for row in rows for value in row.values() if isinstance(value, float)
    ):

        raise FloatingPointError("Non-finite Love number or derivative in ALNA output.")

    return rows


def run_case(case: Case, settings: Settings, root: Path) -> list[dict[str, str | float]]:
    """
    Build and integrate one case entirely within its own worker and cache directory.
    """

    model = build_model(case, settings)
    destination = root / case.name
    destination.mkdir()
    model.compute_love_numbers(
        period_tab_per_degree={2: np.asarray(list(PERIODS.values()), dtype=float)},
        parameters_to_invert=(
            {MANTLE_ALPHA_SYMBOL: settings.mantle_alpha} if settings.compute_partials else {}
        ),
        path=destination,
        format_name=False,
    )
    rows = result_rows(model, case, settings)
    print(f"Completed {case.name}, alpha_asth={case.alpha:.12g}.", flush=True)
    return rows


def publish_current_run(root: Path) -> None:
    """
    Atomically select the latest successful default run without altering earlier runs.
    """

    if root.parent.resolve() != default_run_root().resolve():

        return

    record = {
        "run_directory": root.name,
        "k2_sha256": hashlib.sha256((root / "k2.csv").read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256((root / "plan.json").read_bytes()).hexdigest(),
    }
    temporary = root.parent / f".latest-{uuid4().hex}.json"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root.parent / "latest.json")


def run_cases(root: Path, cases: list[Case], settings: Settings, plan: str) -> None:
    """
    Dispatch isolated spawned workers and publish the deterministic combined table.
    """

    validate_output_directory(root, "alna", kind="data")
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(plan, encoding="utf-8")

    with ProcessPoolExecutor(
        max_workers=min(settings.workers, 12, len(cases)), mp_context=get_context("spawn")
    ) as executor:

        rows = [
            row
            for result in executor.map(run_case, cases, repeat(settings), repeat(root))
            for row in result
        ]

    with (root / "k2.csv").open("w", newline="", encoding="utf-8") as stream:

        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    publish_current_run(root)
    print(f"Results: {root / 'k2.csv'}")


def main() -> None:
    """
    Preview by default; require --run for the requested scientific integrations.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-input", type=Path)
    parser.add_argument("--viscosity", default="VM7")
    parser.add_argument("--mantle-alpha", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--asthenosphere-viscosity", type=float, default=3e19)
    parser.add_argument("--compute-partials", action=BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true")
    options = parser.parse_args()
    settings = Settings(
        options.viscosity,
        options.mantle_alpha,
        options.workers,
        options.asthenosphere_viscosity,
        options.compute_partials,
    )

    if (
        not 0 < settings.mantle_alpha < 1
        or not 1 <= settings.workers <= 12
        or not np.isfinite(settings.asthenosphere_viscosity)
        or settings.asthenosphere_viscosity <= 0
    ):

        parser.error(
            "Require 0 < mantle alpha < 1, 1..12 workers, "
            "and finite positive asthenosphere viscosity."
        )

    input_path = options.alpha_input or default_alpha_output()
    cases = select_cases(input_path, settings.viscosity)
    plan = make_plan(input_path, cases, settings)
    identity = hashlib.sha256(plan.encode()).hexdigest()[:16]
    root = options.output or default_run_root() / identity
    print(plan)
    print(f"Output: {root}")

    if options.run:

        run_cases(root, cases, settings, plan)


if __name__ == "__main__":

    main()
