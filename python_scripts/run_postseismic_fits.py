"""
Refresh the postseismic and tidal fits without workflow_inputs or retained model caches.

Run with no arguments for the default Mf/Mm/18.6-year fit. Reuse verified compatible tidal
results; otherwise compute the 16 cases. Keep only the successful current tidal/inverse runs.
Cleanup occurs after validation of both CSV stages; failures retain prior completed results.
"""

import json
from argparse import ArgumentParser
from pathlib import Path
from re import fullmatch
from shutil import rmtree
from subprocess import run
from sys import executable

import fit_tidal_mantle_alpha as inverse
import post_seismic_tidal_end_members as tidal
from fit_post_seismic import default_alpha_output


def compatible_tidal_run(alpha_input: Path, settings: tidal.Settings) -> Path | None:
    """
    Reuse exact scientific inputs; metadata-only provenance and worker counts do not alter ALNA.
    """

    try:

        source = inverse.discover_run(alpha_input, None)
        saved = json.loads((source / "plan.json").read_text(encoding="utf-8"))
        expected = json.loads(
            tidal.make_plan(
                alpha_input, tidal.select_cases(alpha_input, settings.viscosity), settings
            )
        )

    except (OSError, ValueError):

        return None

    for plan in (saved, expected):

        plan["source_sha256"].pop(str(alpha_input.parent / "provenance.json"), None)
        plan["settings"].pop("workers", None)

    return source if saved == expected else None


def verify_inverse(root: Path, source: Path, alpha_input: Path, mode_mask: str) -> None:
    """
    Reject stale inputs, mismatched mode selection, or missing/corrupt inverse CSVs.
    """

    metadata = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    expected = {
        str(path.resolve()): inverse.file_hash(path)
        for path in inverse.input_files(source, alpha_input)
    }

    if metadata["input_sha256"] != expected or metadata["mode_mask"] != mode_mask:

        raise ValueError("Existing tidal outputs do not match current inputs.")

    for name in ("alpha_fits.csv", "constraint_residuals.csv"):

        if inverse.file_hash(root / name) != metadata["products_sha256"][name]:

            raise ValueError(f"tidal output checksum mismatch: {name}.")


def prune_outputs(source: Path, result: Path) -> None:
    """
    Retain selected CSVs/manifests, removing only owned hash revisions and named model caches.
    """

    plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))

    for case in plan["cases"]:

        name = f"{case['attenuation']}-{case['endpoint']}-Delta-{case['delta']:g}"
        cache = source / name

        if cache.is_dir() and not cache.is_symlink():

            rmtree(cache)

    for current in (source, result):

        for candidate in current.parent.iterdir():

            if (
                candidate != current
                and fullmatch(r"[0-9a-f]{16}", candidate.name)
                and candidate.is_dir()
                and not candidate.is_symlink()
            ):

                rmtree(candidate)


def main() -> None:
    """
    Execute and verify the existing scientific stages, then prune obsolete generated products.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--mode-mask", default="__x_")
    options = parser.parse_args()

    if (
        len(options.mode_mask) != 4
        or set(options.mode_mask) - {"_", "x"}
        or options.mode_mask == "xxxx"
    ):

        parser.error("Mode mask must select at least one of the four modes.")

    scripts = Path(__file__).resolve().parent
    run([executable, str(scripts / "integrate_tidal_constraints.py")], check=True)

    try:

        observations = inverse.selected_constraints(options.mode_mask)

    except ValueError as error:

        parser.error(str(error))
    run([executable, str(scripts / "fit_post_seismic.py"), "--replace"], check=True)
    alpha_input = default_alpha_output()
    settings = tidal.Settings("VM7", 0.15, options.workers, 3e19, True)
    source = compatible_tidal_run(alpha_input, settings)

    if source is None:

        run(
            [
                executable,
                str(scripts / "post_seismic_tidal_end_members.py"),
                "--run",
                "--workers",
                str(options.workers),
            ],
            check=True,
        )
        source = inverse.discover_run(alpha_input, None)

    else:

        print(f"Reusing verified tidal results: {source}", flush=True)

    _, samples = inverse.read_run(source, alpha_input)
    result = inverse.default_fit_output(source, alpha_input, options.mode_mask)

    if not result.exists():

        inverse.publish(result, source, alpha_input, samples, observations)

    verify_inverse(result, source, alpha_input, options.mode_mask)
    run(
        [
            executable,
            str(scripts / "update_study_alphas.py"),
            "--alpha-input",
            str(alpha_input),
            "--tidal-output",
            str(result),
            "--write",
        ],
        check=True,
    )
    prune_outputs(source, result)
    print(f"Postseismic: {alpha_input}\nTidal: {source / 'k2.csv'}")
    print(f"Tidal constraints: {result / 'alpha_fits.csv'}")
    print(f"Residuals: {result / 'constraint_residuals.csv'}")


if __name__ == "__main__":

    main()
