"""
Refresh study alpha defaults and their documentation from verified postseismic/tidal fits.
"""

import argparse
import ast
import csv
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite
from pathlib import Path

import fit_tidal_mantle_alpha as inverse
import post_seismic_tidal_end_members as tidal
from fit_post_seismic import default_alpha_output
from run_postseismic_fits import verify_inverse

WORKSPACE = Path(__file__).resolve().parents[1]


def rounded(value: float) -> str:
    """
    Round physical alpha to the nearest hundredth, with decimal ties rounded upward.
    """

    result = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    if not 0 < result < 1:

        raise ValueError("Rounded alpha must be strictly between zero and one.")

    return str(result)


def derive_alphas(alpha_input: Path, result: Path, reference: str) -> dict[str, tuple[str, ...]]:
    """
    Use postseismic extrema, tidal one-sigma bounds and the PREM/VM7 reference.
    """

    source = inverse.discover_run(alpha_input, None)
    metadata = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    verify_inverse(result, source, alpha_input, metadata["mode_mask"])

    with (result / "alpha_fits.csv").open(newline="", encoding="utf-8") as stream:

        estimates = list(csv.DictReader(stream))

    cases = tidal.select_cases(alpha_input, "VM7")
    endpoint = f"reference_{reference}"
    asth_reference = [
        case.alpha for case in cases if case.attenuation == "PREM" and case.endpoint == endpoint
    ]
    mantle_reference = [
        float(row["alpha_non_asth_fit"])
        for row in estimates
        if row["attenuation"] == "PREM" and row["endpoint"] == endpoint
    ]

    if len(asth_reference) != 1 or len(mantle_reference) != 1:

        raise ValueError("The selected PREM reference must exist exactly once in both fits.")

    asth = [case.alpha for case in cases]
    mantle = [float(row["alpha_non_asth_fit"]) for row in estimates]
    mantle_low = [float(row["alpha_minus_1sigma"]) for row in estimates]
    mantle_high = [float(row["alpha_plus_1sigma"]) for row in estimates]

    if not all(
        isfinite(value) and 0 < value < 1 for value in asth + mantle + mantle_low + mantle_high
    ):

        raise ValueError("Fitted alpha values must be finite and strictly between zero and one.")
    return {
        "asthenosphere": (rounded(min(asth)), rounded(max(asth)), rounded(asth_reference[0])),
        "mantle": (
            rounded(min(mantle_low)),
            rounded(max(mantle_high)),
            rounded(mantle_reference[0]),
        ),
    }


def replace_once(text: str, pattern: str, replacement: str) -> str:
    """
    Reject drift in maintained source rather than silently leaving stale configuration.
    """

    updated, count = re.subn(pattern, lambda unused_match: replacement, text, flags=re.MULTILINE)

    if count != 1:

        raise ValueError(f"Expected one update target for {pattern!r}; found {count}.")

    return updated


def source_update(path: Path, values: dict[str, tuple[str, ...]]) -> str:
    """
    Replace the maintained ALNA alpha constants.
    """

    asth_min, asth_max, asth_ref = values["asthenosphere"]
    mantle_min, mantle_max, mantle_ref = values["mantle"]
    text = path.read_text(encoding="utf-8")
    asth_axis = f"({asth_min},)" if asth_min == asth_max else f"({asth_min}, {asth_max})"
    mantle_axis = (
        f"({mantle_min},)" if mantle_min == mantle_max else f"({mantle_min}, {mantle_max})"
    )
    assignments = {
        "ASTHENOSPHERE_ALPHAS": asth_axis,
        "INTERMEDIATE_ASTHENOSPHERE_ALPHAS": asth_axis,
        "MANTLE_ALPHAS": mantle_axis,
        "INTERMEDIATE_MANTLE_ALPHAS": mantle_axis,
        "REFERENCE_MANTLE_ALPHAS": f"({mantle_ref},)",
        "REFERENCE_ASTHENOSPHERE_ALPHA": asth_ref,
    }

    return update_assignments(text, assignments)


def update_assignments(text: str, assignments: dict[str, str]) -> str:
    """
    Replace complete Python assignments and validate the resulting source.
    """

    lines = text.splitlines(keepends=True)
    found = set()

    for node in reversed(ast.parse(text).body):

        if isinstance(node, ast.Assign) and len(node.targets) == 1:

            target = node.targets[0]

            if isinstance(target, ast.Name) and target.id in assignments:

                lines[node.lineno - 1 : node.end_lineno] = [
                    f"{target.id} = {assignments[target.id]}\n"
                ]
                found.add(target.id)

    if found != set(assignments):

        raise ValueError("Missing alpha configuration assignments.")

    text = "".join(lines)
    compile(text, "study alpha configuration", "exec")

    return text


def comparison_update(path: Path, values: dict[str, tuple[str, ...]]) -> str:
    """
    Refresh the alpha rows of the readable parameter comparison.
    """

    asth_min, asth_max, asth_ref = values["asthenosphere"]
    mantle_min, mantle_max, mantle_ref = values["mantle"]
    text = path.read_text(encoding="utf-8")

    for label, low, high, ref in (
        ("Asthenosphere α", asth_min, asth_max, asth_ref),
        ("Mantle α below asthenosphere", mantle_min, mantle_max, mantle_ref),
    ):

        row = f'<tr><th scope="row">{label}</th><td data-study="Test">—</td>'
        row += f'<td data-study="Intermediate">{low}, {high}</td>'
        row += f'<td data-study="Full">{low}, {high}</td>'
        row += f'<td data-study="Reference">{ref}</td></tr>'
        text = replace_once(text, rf'^<tr><th scope="row">{label}</th>.*$', row)

    return text


def updates(root: Path, values: dict[str, tuple[str, ...]]) -> dict[Path, str]:
    """
    Prepare all source and documentation replacements before writing any file.
    """

    source = root / "alna/alna/load_study_design.py"
    comparison = root / "load_models/docs/PIPELINE_PARAMETERS.html"
    changes = {
        source: source_update(source, values),
        comparison: comparison_update(comparison, values),
    }
    mantle_ref = values["mantle"][2]
    path = root / "load_models/docs/FULL_PIPELINE.md"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"--mantle-alpha [0-9.]+", f"--mantle-alpha {mantle_ref}", text)
    text = re.sub(r"shared alpha [0-9.]+ reference", f"shared alpha {mantle_ref} reference", text)
    changes[path] = text
    path = root / "python_scripts/run_load_workflow.sh"
    text = path.read_text(encoding="utf-8")
    text = replace_once(text, r"^mantle_alpha=[0-9.]+$", f"mantle_alpha={mantle_ref}")
    text = replace_once(
        text,
        r"^\[\[ \$mantle_alpha == [0-9.]+ \]\] \|\| \{$",
        f"[[ $mantle_alpha == {mantle_ref} ]] || {{",
    )
    text = re.sub(r"--mantle-alpha [0-9.]+", f"--mantle-alpha {mantle_ref}", text)
    changes[path] = text
    return changes


def main() -> None:
    """
    Preview by default; --write replaces current defaults, never saved scientific studies.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-input", type=Path)
    parser.add_argument("--tidal-output", type=Path)
    parser.add_argument("--mode-mask", default="__x_")
    parser.add_argument("--reference", choices=("boulze", "klein"), default="boulze")
    parser.add_argument("--write", action="store_true")
    options = parser.parse_args()
    alpha_input = options.alpha_input or default_alpha_output()
    source = inverse.discover_run(alpha_input, None)
    result = options.tidal_output or inverse.default_fit_output(
        source, alpha_input, options.mode_mask
    )
    values = derive_alphas(alpha_input, result, options.reference)
    changes = updates(WORKSPACE, values)
    print(
        json.dumps(
            {
                "alpha_input": str(alpha_input),
                "tidal_output": str(result),
                "reference": options.reference,
                "alphas_min_max_ref": values,
                "files": [str(path) for path in changes],
            },
            indent=2,
        )
    )

    if options.write:

        for path, text in changes.items():

            path.write_text(text, encoding="utf-8")


if __name__ == "__main__":

    main()
