"""
Checks persistent constraint checksums, scientific mode contracts, and missing-input failures.
"""

import hashlib
import json
from pathlib import Path

import pytest

from alna import tidal_constraints
from alna.tidal_constraints import ConstraintTable, LoveConstraint


def write_fixture(root: Path) -> Path:
    """
    Publish a synthetic complete table independent of configured common-data products.
    """

    rows = [
        LoveConstraint(
            period_label=label,
            period_years=period,
            real=0.31,
            imag=-0.004,
            sigma_real=0.005,
            sigma_imag=0.003,
            attribution="Synthetic integration",
        )
        for label, period in (
            ("Mf", 13.66 / 365.25),
            ("Mm", 27.55 / 365.25),
            ("Chandler", 433.7 / 365.25),
        )
    ]
    rows.append(
        LoveConstraint(
            attribution="Paper",
            sigma_imag=0.008,
            sigma_real=0.030,
            imag=-0.024,
            real=0.335,
            period_years=18.6,
            period_label="18.6-year",
        )
    )
    path = root / "fit_constraints.json"
    path.write_text(
        ConstraintTable(
            constraints=rows, elastic_k2=0.2983, sensitivity=-0.0006, provenance="provenance.json"
        ).model_dump_json()
    )
    provenance = root / "provenance.json"
    provenance.write_text(json.dumps({"source_sha256": {}}))
    (root / "latest.json").write_text(
        json.dumps(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "provenance_sha256": hashlib.sha256(provenance.read_bytes()).hexdigest(),
            }
        )
    )
    return path


def test_published_constraints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Read the current exact file and reject corruption instead of reconstructing fallback values.
    """

    monkeypatch.setattr(tidal_constraints, "constraint_root", lambda: tmp_path)

    with pytest.raises(FileNotFoundError, match="Generate tidal constraints first"):

        tidal_constraints.read_constraints()

    path = write_fixture(tmp_path)
    table = tidal_constraints.read_constraints()
    assert table.constraints[0].real == 0.31
    assert table.constraints[-1].imag == -0.024
    assert tidal_constraints.constraint_file() == path
    path.write_text(path.read_text() + " ")

    with pytest.raises(ValueError, match="checksum mismatch"):

        tidal_constraints.read_constraints()


@pytest.mark.parametrize("mutation", ["duplicate", "period", "paper"])
def test_constraint_scientific_contract(tmp_path: Path, mutation: str) -> None:
    """
    Reject duplicate modes, wrong periods, and replacement of the direct paper observation.
    """

    path = write_fixture(tmp_path)
    table = json.loads(path.read_text())

    if mutation == "duplicate":

        table["constraints"][0] = table["constraints"][1]

    elif mutation == "period":

        table["constraints"][0]["period_years"] = 0.04

    else:

        table["constraints"][-1]["real"] = 0.337

    path.write_text(json.dumps(table))

    with pytest.raises(ValueError):

        tidal_constraints.read_constraints(path)
