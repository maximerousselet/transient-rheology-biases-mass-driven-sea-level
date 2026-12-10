"""
Integrate prescribed tidal attenuation and publish persistent Love-number fit constraints.
"""

import csv
import hashlib
import json
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from alna.parameters import SolidEarthParameters
from alna.study_records import atomic_json
from alna.tidal_comparison import integrate_prescribed_attenuation
from alna.tidal_constraints import (
    ConstraintTable,
    LoveConstraint,
    constraint_root,
    read_constraints,
)
from symbolic_base_models import output_directory, validate_output_directory

WORKSPACE = Path(__file__).resolve().parents[1]


class Observation(BaseModel):
    """
    Dimensionless attenuation and independent marginal errors at a positive period in years.
    """

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    label: str
    period_years: float = Field(gt=0)
    real: float
    imaginary: float
    sigma_real: float = Field(ge=0)
    sigma_imaginary: float = Field(ge=0)


def evaluate_observation(
    observation: Observation, parameters: SolidEarthParameters, root: Path
) -> dict[str, str | float]:
    """
    Compute full responses and the integrated elastic tangent without a fitted conversion ratio.
    """

    period = observation.period_years
    real, imaginary = observation.real, observation.imaginary
    cases = {
        "elastic": (0.0, 0.0),
        "central": (real, imaginary),
        "real_minus": (real - 0.01, imaginary),
        "real_plus": (real + 0.01, imaginary),
        "imaginary_minus": (real, imaginary - 0.01),
        "imaginary_plus": (real, imaginary + 0.01),
        "tangent_minus": (-0.01, 0.0),
        "tangent_plus": (0.01, 0.0),
    }
    responses: dict[str, complex] = {}
    archive: dict[str, object] = {}

    for name, (case_real, case_imaginary) in cases.items():

        print(f"{observation.label}: {name}", flush=True)
        values = integrate_prescribed_attenuation(period, case_real, case_imaginary, parameters)
        responses[name] = complex(values[2, 2])
        archive[name] = {
            "f_r": case_real,
            "f_i": case_imaginary,
            "real": values.real.tolist(),
            "imaginary": values.imag.tolist(),
        }

    (root / "responses.json").write_text(json.dumps(archive, indent=2) + "\n")
    return compare_responses(observation, responses)


def compare_responses(
    observation: Observation, responses: dict[str, complex]
) -> dict[str, str | float]:
    """
    Propagate independent marginal errors locally and retain signed complex differences.
    """

    elastic = responses["elastic"]
    full = responses["central"]
    sensitivity = (responses["tangent_plus"] - responses["tangent_minus"]) / 0.02
    linear = elastic + sensitivity * complex(observation.real, observation.imaginary)
    real_column = (responses["real_plus"] - responses["real_minus"]) / 0.02 * observation.sigma_real
    imaginary_column = (
        (responses["imaginary_plus"] - responses["imaginary_minus"])
        / 0.02
        * observation.sigma_imaginary
    )
    full_sigma_real = float(np.hypot(real_column.real, imaginary_column.real))
    full_sigma_imaginary = float(np.hypot(real_column.imag, imaginary_column.imag))
    return {
        "label": observation.label,
        "period_years": observation.period_years,
        "f_r": observation.real,
        "f_i": observation.imaginary,
        "elastic_k2": elastic.real,
        "integrated_sensitivity": sensitivity.real,
        "linear_real": linear.real,
        "linear_imaginary": linear.imag,
        "linear_sigma_real": abs(sensitivity) * observation.sigma_real,
        "linear_sigma_imaginary": abs(sensitivity) * observation.sigma_imaginary,
        "full_real": full.real,
        "full_imaginary": full.imag,
        "full_sigma_real": full_sigma_real,
        "full_sigma_imaginary": full_sigma_imaginary,
    }


def main() -> None:
    """
    Publish a new persistent comparison directory; never replace an existing result.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=WORKSPACE / "scientific_inputs/tidal_constraints/constraints.json",
    )
    parser.add_argument("--point", type=float, nargs=3, metavar=("PERIOD_YEARS", "FR", "FI"))
    parser.add_argument("--sigma", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--atol", type=float, default=1e-14)
    options = parser.parse_args()

    if options.point is None:

        observations = TypeAdapter(list[Observation]).validate_json(options.input.read_text())

    else:

        period, real, imaginary = options.point
        observations = [
            Observation(
                label="custom",
                period_years=period,
                real=real,
                imaginary=imaginary,
                sigma_real=options.sigma[0],
                sigma_imaginary=options.sigma[1],
            )
        ]

    if not observations:

        parser.error("At least one observation is required.")

    if not all(np.isfinite(value) and value > 0 for value in (options.rtol, options.atol)):

        parser.error("Integration tolerances must be finite and positive.")

    parameters = SolidEarthParameters(compute_partials=False)
    parameters.model.structure_parameters.dynamic_term = False
    parameters.integration_parameters.rtol = options.rtol
    parameters.integration_parameters.atol = options.atol
    root = options.output or (
        output_directory("alna", usage="scripts")
        / "tidal_constraints"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    validate_output_directory(root, "alna")
    root.mkdir(parents=True, exist_ok=False)
    rows = []

    for index, observation in enumerate(observations):

        case_root = root / str(index)
        case_root.mkdir()
        rows.append(evaluate_observation(observation, parameters, case_root))

    with (root / "constraints.csv").open("w", newline="") as stream:

        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    write_provenance(root, observations, parameters)

    if (
        options.point is None
        and options.input.resolve()
        == (WORKSPACE / "scientific_inputs/tidal_constraints/constraints.json")
        and options.output is None
    ):

        publish_constraints(root, rows)

    print(root / "constraints.csv")


def publish_constraints(root: Path, rows: list[dict[str, str | float]]) -> None:
    """
    Publish a complete verified constraint table, then atomically advance the current pointer.
    """

    labels = {"Mf": "Mf", "Mm": "Mm", "Chandler (F&C)": "Chandler"}
    constraints = [
        LoveConstraint(
            period_label=labels[str(row["label"])],
            period_years=float(row["period_years"]),
            real=float(row["full_real"]),
            imag=float(row["full_imaginary"]),
            sigma_real=float(row["full_sigma_real"]),
            sigma_imag=float(row["full_sigma_imaginary"]),
            attribution="Benjamin et al. (2006), Table 2; integrated PREM body-tide response",
        )
        for row in rows
        if str(row["label"]) in labels
    ]
    constraints.append(
        LoveConstraint(
            period_label="18.6-year",
            period_years=18.6,
            real=0.335,
            imag=-0.024,
            sigma_real=0.030,
            sigma_imag=0.008,
            attribution="Benjamin et al. (2006), ocean-corrected direct paper estimate",
        )
    )
    table = ConstraintTable(
        constraints=constraints,
        elastic_k2=float(rows[0]["elastic_k2"]),
        sensitivity=float(rows[0]["integrated_sensitivity"]),
        provenance="provenance.json",
    )
    path = root / "fit_constraints.json"
    path.write_text(table.model_dump_json(indent=2) + "\n")
    read_constraints(path)
    atomic_json(
        constraint_root() / "latest.json",
        {
            "file": str(path.relative_to(constraint_root())),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "provenance_sha256": hashlib.sha256(
                (root / "provenance.json").read_bytes()
            ).hexdigest(),
        },
    )
    print(f"Published fit constraints: {path}")


def write_provenance(
    root: Path, observations: list[Observation], parameters: SolidEarthParameters
) -> None:
    """
    Record source hashes, numerical controls, inputs, and interpretation of uncertainties.
    """

    source_paths = [
        Path(__file__),
        WORKSPACE / "scientific_inputs/tidal_constraints/constraints.json",
        *sorted((WORKSPACE / "alna/alna").glob("*.py")),
        *sorted((WORKSPACE / "alna/solid_earth_model_profile_descriptions").rglob("*.json")),
    ]
    provenance = {
        "observations": [observation.model_dump() for observation in observations],
        "parameters": parameters.model_dump(),
        "source": "Benjamin et al. (2006), Table 2, doi:10.1111/j.1365-246X.2006.02915.x",
        "assumptions": (
            "PREM, static degree 2, elastic crust/core, fixed bulk modulus; "
            "independent f errors, local Jacobian propagated errors"
        ),
        "axes": ["load,shear,potential", "h,l,k"],
        "tangent_step": 0.01,
        "source_sha256": {
            str(path.relative_to(WORKSPACE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":

    main()
