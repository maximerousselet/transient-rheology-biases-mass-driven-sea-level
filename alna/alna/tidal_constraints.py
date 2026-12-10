"""
Read verified persistent tidal Love-number constraints without implicit integration.
"""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from symbolic_base_models import output_directory

__all__ = [
    "LoveConstraint",
    "ConstraintTable",
    "constraint_root",
    "constraint_file",
    "read_constraints",
]


class LoveConstraint(BaseModel):
    """
    Signed body-tide k2 and independent marginal standard errors at a period in years.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    period_label: str
    period_years: float = Field(gt=0)
    real: float
    imag: float
    sigma_real: float = Field(gt=0)
    sigma_imag: float = Field(gt=0)
    attribution: str


class ConstraintTable(BaseModel):
    """
    Integrated constraints and the numerical elastic tangent used by optional linear plots.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    constraints: list[LoveConstraint]
    elastic_k2: float
    sensitivity: float
    provenance: str


def constraint_root() -> Path:
    """
    Return the producing workflow's persistent root without creating it.
    """

    return output_directory("alna", usage="scripts") / "tidal_constraints"


def constraint_file() -> Path:
    """
    Resolve the last completely published table and verify its pinned checksum.
    """

    root = constraint_root()

    try:

        pointer = json.loads((root / "latest.json").read_text())
        relative = Path(pointer["file"])

        if relative.is_absolute() or ".." in relative.parts:

            raise ValueError("Invalid tidal constraint publication path.")

        path = root / relative

        if hashlib.sha256(path.read_bytes()).hexdigest() != pointer["sha256"]:

            raise ValueError("tidal constraint table checksum mismatch.")

        provenance_path = path.parent / "provenance.json"

        if hashlib.sha256(provenance_path.read_bytes()).hexdigest() != pointer["provenance_sha256"]:

            raise ValueError("tidal constraint provenance checksum mismatch.")

        provenance = json.loads(provenance_path.read_text())
        workspace = Path(__file__).resolve().parents[2]

        for name, digest in provenance["source_sha256"].items():

            if hashlib.sha256((workspace / name).read_bytes()).hexdigest() != digest:

                raise ValueError("tidal constraints are stale; regenerate their integration.")

    except FileNotFoundError as error:

        raise FileNotFoundError(
            "Generate tidal constraints first: workspace_venv/bin/python "
            "python_scripts/integrate_tidal_constraints.py."
        ) from error

    return path


def read_constraints(path: Path | None = None) -> ConstraintTable:
    """
    Require all canonical periods and retain the paper's direct 18.6-year observation.
    """

    table = ConstraintTable.model_validate_json(
        (constraint_file() if path is None else path).read_text()
    )
    expected = {
        "Mf": 13.66 / 365.25,
        "Mm": 27.55 / 365.25,
        "Chandler": 433.7 / 365.25,
        "18.6-year": 18.6,
    }

    if len(table.constraints) != 4 or {row.period_label for row in table.constraints} != set(
        expected
    ):

        raise ValueError("tidal constraints must contain the four canonical modes exactly once.")

    for row in table.constraints:

        if abs(row.period_years - expected[row.period_label]) > 1e-12:

            raise ValueError("tidal constraint period differs from its canonical value.")

        if row.period_label == "18.6-year" and (
            row.real,
            row.imag,
            row.sigma_real,
            row.sigma_imag,
        ) != (0.335, -0.024, 0.030, 0.008):

            raise ValueError("The direct paper 18.6-year constraint must remain unchanged.")

    return table
