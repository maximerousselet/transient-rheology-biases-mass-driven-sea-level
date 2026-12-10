"""
Infer bounded-attenuation alpha from the local postseismic Burgers scenarios.

Run from the workspace with workspace_venv/bin/python python_scripts/fit_post_seismic.py.
Use --attenuation PREM Resovsky and --viscosity VM7 VM5a to select shipped profiles.
Default fits use the full softest Q_mu layer overlapping the named viscosity asthenosphere.
Its transient compliance is concentrated from the papers' 200 km layer into that full layer.
--legacy-layer-fits retains unscaled fits for every viscosity/Q_mu layer intersection.
Currently supports piecewise-constant Q_mu; varying polynomials fail explicitly.

Scientific references:
- Boulze, H., Fleitout, L., Klein, E., and Vigny, C., "Asthenosphere rheology and the
  continental-scale interseismic deformation driven by repeated megathrust earthquakes:
  Insights from the South American plate" (preprint),
  https://eartharxiv.org/repository/view/14789/.
  B1--B4 are bounding comparison scenarios, not estimates of parameter uncertainty.
- Klein et al. (2016), "Afterslip and viscoelastic relaxation model inferred from the
  large-scale post-seismic deformation following the 2010 Mw 8.8 Maule earthquake
  (Chile)", Geophysical Journal International, 205, 1455--1472,
  https://doi.org/10.1093/gji/ggw086, Figure 12 (two-Kelvin reference).
Only alpha is fitted, using 101 log-spaced recoverable-creep samples over 1--100 years
by default; --fit-years MIN MAX changes the window and records it in provenance.json.
For f=active_thickness/200 km, eta_K is multiplied by f and mu0/mu_K divided by f.
Kelvin times are unchanged; Delta=sum(mu0/mu_K), S=Delta/(1+Delta).
mu0=64 GPa and tau_l=1/3.09e-4 seconds; Klein uses this scalar elastic approximation.
The bounded modulus spectrum is tau**alpha/Q_mu d(log(tau)), using seconds (tau_0=1 s).
Its integral S determines tau_h; its inverse Laplace transform gives recoverable creep.
This is ALNA's bounded law with use_adimensionalization_tau_0=False, not the alternative
reference-time convention. Maxwell flow cancels in this comparison; viscosity profiles
select geometry only, and do not replace the postseismic Kelvin parameters.
Formal sigma_alpha assumes independent equal-variance residuals, with all inputs exact;
it is a local fitting diagnostic, not a scientific confidence interval.

Outputs: common_data/{data,figures}/scripts/alna/post_seismic_equivalence/ via the configured
path API. alpha.csv retains every profile/depth/scenario association, fits.csv the unique
Q/thickness/scenario fits, and provenance.json the parameters and profile hashes. alpha.pdf plots
every retained alpha segment; curves are not thickness averages. --replace replaces only
these named products; default execution refuses existing products. Explicit --data-output
and --figure-output permit alternate exports. Inputs and all defaults live in this script
and the versioned ALNA profiles.
"""

import csv
import hashlib
import json
from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy.linalg import eigh
from scipy.optimize import least_squares

from alna import SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH, SolidEarthModelDescription
from symbolic_base_models import EARTH_RADIUS, output_directory, validate_output_directory

YEAR = 365.25 * 86400.0
REFERENCE_THICKNESS_KM = 200.0
MU0 = 64e9
TAU_L = 1.0 / 3.09e-4
FIT_YEARS = (1.0, 100.0)
ALPHA_BOUNDS = (1e-4, 1.0)
GL_X, GL_W = leggauss(96)
type FloatArray = NDArray[np.float64]
type Record = dict[str, str | float | int]


class AlphaProvenance(BaseModel):
    """
    Optional output hashes preserve compatibility with the original producer exports.
    """

    sources_sha256: dict[str, str]
    products_sha256: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class BurgersModel:
    """
    Kelvin viscosities in Pa s and corresponding unrelaxed-to-Kelvin modulus ratios.
    """

    name: str
    viscosities: tuple[float, ...]
    ratios: tuple[float, ...]


MODELS = (
    BurgersModel("Reference", (2.7e18,), (5.0,)),
    BurgersModel("B1", (3e18,), (5.0,)),
    BurgersModel("B2", (3e18,), (15.0,)),
    BurgersModel("B3", (4.5e18,), (3.4,)),
    BurgersModel("B4", (4.5e18,), (15.0,)),
    BurgersModel("Two-Kelvin-Voigt reference", (4.8e18, 7.4e17), (1 / 3.9, 5.0)),
)


@dataclass(frozen=True)
class Interval:
    """
    Positive-width intersection of a named asthenosphere and an attenuation layer.
    """

    viscosity_profile: str
    asthenosphere_layer: str
    attenuation_profile: str
    attenuation_layer: str
    depth_top_km: float
    depth_bottom_km: float
    q_mu: float


def load_profile(name: str, component: str) -> SolidEarthModelDescription:
    """
    Load a shipped ALNA profile and validate its dimensional layer geometry.
    """

    profile = SolidEarthModelDescription(
        name=name, path=SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH / component
    )
    bounds = np.asarray(profile.r_limits)

    if (
        len(bounds) != len(profile.layer_names) + 1
        or not np.all(np.isfinite(bounds))
        or np.any(np.diff(bounds) <= 0)
        or bounds[0] < 0
        or bounds[-1] != EARTH_RADIUS
    ):

        raise ValueError(f"Invalid Earth profile geometry for {component}/{name}.")

    return profile


def intersect_profiles(viscosity: str, attenuation: str) -> list[Interval]:
    """
    Retain every Q_mu layer inside the viscosity profile's named asthenosphere.
    """

    viscous = load_profile(viscosity, "viscous")
    quality = load_profile(attenuation, "attenuation")
    intervals = []

    for index, name in enumerate(viscous.layer_names):

        if "ASTHENOSPHERE" not in name.upper() or "NON" in name.upper():

            continue

        lower, upper = viscous.r_limits[index : index + 2]
        covered = 0.0

        for layer, attenuation_name in enumerate(quality.layer_names):

            bottom = max(lower, quality.r_limits[layer])
            top = min(upper, quality.r_limits[layer + 1])

            if top <= bottom:

                continue

            coefficients = quality.numeric_polynomials[r"Q_\mu"][layer]

            if len(coefficients) != 1 or not np.isfinite(coefficients[0]) or coefficients[0] <= 0:

                raise ValueError("Overlapping Q_mu layers must be finite positive constants.")

            intervals.append(
                Interval(
                    viscosity,
                    name,
                    attenuation,
                    attenuation_name,
                    (EARTH_RADIUS - top) / 1000,
                    (EARTH_RADIUS - bottom) / 1000,
                    coefficients[0],
                )
            )
            covered += top - bottom

        if not np.isclose(covered, upper - lower, rtol=0, atol=1e-5):

            raise ValueError(f"Incomplete attenuation coverage of {viscosity}/{name}.")

    if not intervals:

        raise ValueError(f"No named asthenosphere found in {viscosity}.")

    return intervals


def softest_intervals(viscosity: str, attenuation: str) -> list[Interval]:
    """
    Select complete lowest-Q layers touching the named asthenosphere, without clipping them.
    """

    overlaps = intersect_profiles(viscosity, attenuation)
    minimum = min(item.q_mu for item in overlaps)
    quality = load_profile(attenuation, "attenuation")
    selected = []

    for item in overlaps:

        if item.q_mu != minimum:

            continue

        index = quality.layer_names.index(item.attenuation_layer)
        lower, upper = quality.r_limits[index : index + 2]
        selected.append(
            Interval(
                item.viscosity_profile,
                item.asthenosphere_layer,
                item.attenuation_profile,
                item.attenuation_layer,
                (EARTH_RADIUS - upper) / 1000,
                (EARTH_RADIUS - lower) / 1000,
                item.q_mu,
            )
        )

    return list(dict.fromkeys(selected))


def thickness_scaled_model(model: BurgersModel, scale: float) -> BurgersModel:
    """
    Preserve thickness-integrated transient creep and each Kelvin time at uniform stress.
    """

    if not np.isfinite(scale) or scale <= 0:

        raise ValueError("Thickness scale must be finite and positive.")

    return BurgersModel(
        model.name,
        tuple(value * scale for value in model.viscosities),
        tuple(value / scale for value in model.ratios),
    )


def band_spectrum(alpha: float, strength: float, q_mu: float) -> tuple[FloatArray, FloatArray]:
    """
    Discretize the modulus spectrum with its strength-constrained upper cutoff.
    """

    width = np.log1p(alpha * q_mu * strength / TAU_L**alpha) / alpha
    tau = np.exp(np.log(TAU_L) + 0.5 * width * (GL_X + 1))
    weights = 0.5 * width * GL_W * tau**alpha / q_mu
    return tau, weights


def band_creep(time: FloatArray, alpha: float, strength: float, q_mu: float) -> FloatArray:
    """
    Invert the discrete modulus spectrum by a symmetric rank-one eigenproblem.
    """

    tau, weights = band_spectrum(alpha, strength, q_mu)
    rates = 1 / tau
    vector = np.sqrt(weights * rates)
    eigenvalues, eigenvectors = eigh(np.diag(rates) - np.outer(vector, vector), check_finite=False)

    if np.any(eigenvalues <= 0):

        raise FloatingPointError("Non-positive creep-mode rate.")

    amplitudes = (eigenvectors.T @ vector) ** 2 / eigenvalues
    return 1 + (-np.expm1(-time[:, None] * eigenvalues)) @ amplitudes


def burgers_creep(time: FloatArray, model: BurgersModel) -> FloatArray:
    """
    Return normalized recoverable creep, excluding the common Maxwell dashpot.
    """

    ratios = np.asarray(model.ratios)
    tau = np.asarray(model.viscosities) * ratios / MU0
    return 1 + np.sum(ratios * (-np.expm1(-time[:, None] / tau)), axis=1)


def fit_model(
    model: BurgersModel, q_mu: float, fit_years: tuple[float, float] = FIT_YEARS
) -> Record:
    """
    Fit alpha alone, retaining the original multistart and local covariance calculation.
    """

    time = np.geomspace(*fit_years, 101) * YEAR
    delta = sum(model.ratios)
    strength = delta / (1 + delta)
    target = burgers_creep(time, model)

    def residuals(parameters: FloatArray) -> FloatArray:
        """
        Compare recoverable creep at the common log-spaced times.
        """

        return band_creep(time, float(parameters[0]), strength, q_mu) - target

    solutions = []

    for start in (0.08, 0.14, 0.17, 0.20, 0.30, 0.60, 0.90):

        try:

            solution = least_squares(
                residuals,
                x0=[start],
                bounds=ALPHA_BOUNDS,
                jac="3-point",
                diff_step=1e-5,
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
                max_nfev=2000,
            )

        except (FloatingPointError, np.linalg.LinAlgError):

            continue

        if solution.success and np.all(np.isfinite(solution.fun)):

            solutions.append(solution)

    if not solutions:

        raise RuntimeError(f"No fit converged for {model.name}, Q_mu={q_mu}.")

    best = min(solutions, key=lambda solution: solution.cost)
    alpha = float(best.x[0])

    if min(alpha - ALPHA_BOUNDS[0], ALPHA_BOUNDS[1] - alpha) < 1e-5:

        raise RuntimeError(f"Alpha reached a bound for {model.name}, Q_mu={q_mu}.")

    rss = float(best.fun @ best.fun)
    information = float(best.jac[:, 0] @ best.jac[:, 0])

    if not np.isfinite(information) or information <= 0:

        raise RuntimeError("No identifiable local alpha sensitivity.")

    return {
        "model": model.name,
        "Q_mu": q_mu,
        "alpha": alpha,
        "Delta": delta,
        "S": strength,
        "sigma_alpha": float(np.sqrt(rss / (time.size - 1) / information)),
        "normalized_creep_RMS": float(np.sqrt(rss / time.size)),
        "tau_h_s": float(TAU_L * np.exp(np.log1p(alpha * q_mu * strength / TAU_L**alpha) / alpha)),
        "residual_degrees_of_freedom": time.size - 1,
    }


def write_csv(path: Path, records: list[Record]) -> None:
    """
    Save numerical results with explicit column names and full float precision.
    """

    with path.open("w", newline="", encoding="utf-8") as stream:

        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_results(
    path: Path,
    intervals: list[Interval],
    fits: dict[tuple[str, float, float], Record],
    fit_years: tuple[float, float] = FIT_YEARS,
) -> None:
    """
    Plot all depth segments, grouping shared geometry without averaging alpha.
    """

    names = list(dict.fromkeys(interval.attenuation_profile for interval in intervals))
    figure, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6), squeeze=False)

    for axis, name in zip(axes[0], names):

        selected = list(
            dict.fromkeys(
                (item.depth_top_km, item.depth_bottom_km, item.q_mu)
                for item in intervals
                if item.attenuation_profile == name
            )
        )

        for index, model in enumerate(MODELS):

            for top, bottom, quality in selected:

                axis.plot(
                    [float(fits[model.name, quality, bottom - top]["alpha"])] * 2,
                    [top, bottom],
                    color=f"C{index}",
                    linewidth=2,
                    label=model.name if (top, bottom, quality) == selected[0] else None,
                )

        for top, bottom, quality in selected:

            axis.text(
                0.02,
                (top + bottom) / 2,
                f"Qμ={quality:g}",
                transform=axis.get_yaxis_transform(),
                fontsize=9,
            )

        axis.set(title=name, xlabel="Fitted α", ylabel="Depth (km)")
        axis.invert_yaxis()
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)

    figure.suptitle(
        "Postseismic Burgers equivalence · recoverable creep, "
        f"{fit_years[0]:g}–{fit_years[1]:g} years"
    )
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def default_alpha_output() -> Path:
    """
    Return the canonical generated alpha CSV consumed by downstream workflows.
    """

    return output_directory("alna", usage="scripts") / "post_seismic_equivalence/alpha.csv"


def verify_alpha_output(path: Path) -> None:
    """
    Check available producer output hashes and unchanged scientific profile inputs.
    """

    provenance = path.parent / "provenance.json"

    if not provenance.exists():

        return

    record = AlphaProvenance.model_validate_json(provenance.read_text(encoding="utf-8"))
    expected = record.products_sha256.get(path.name)

    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:

        raise ValueError("Alpha CSV does not match its producer provenance; regenerate it.")

    for name, digest in record.sources_sha256.items():

        source = Path(name)

        if "solid_earth_model_profile_descriptions" in source.parts and (
            not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest() != digest
        ):

            raise ValueError(f"Postseismic input profile has changed; regenerate alpha: {source}.")


def export_results(options: Namespace, intervals: list[Interval]) -> None:
    """
    Fit unique Q/thickness/scenario pairs and publish only this workflow's named products.
    """

    data = options.data_output or default_alpha_output().parent
    fit_years = (float(options.fit_years[0]), float(options.fit_years[1]))
    figures = (
        options.figure_output
        or output_directory("alna", usage="scripts", kind="figures") / "post_seismic_equivalence"
    )
    validate_output_directory(data, "alna", kind="data")
    validate_output_directory(figures, "alna", kind="figures")
    products = [
        data / "fits.csv",
        data / "alpha.csv",
        data / "provenance.json",
        figures / "alpha.pdf",
    ]

    if not options.replace and any(path.exists() for path in products):

        raise FileExistsError("Output products already exist; choose new paths or use --replace.")

    fits = {}

    for quality, thickness in sorted(
        {(item.q_mu, item.depth_bottom_km - item.depth_top_km) for item in intervals}
    ):

        scale = 1.0 if options.legacy_layer_fits else thickness / REFERENCE_THICKNESS_KM

        for model in MODELS:

            print(
                f"Fitting Q_mu={quality:g}, thickness={thickness:g} km, {model.name}...", flush=True
            )
            local = thickness_scaled_model(model, scale)
            fits[model.name, quality, thickness] = fit_model(local, quality, fit_years) | {
                "layer_selection": (
                    "all_overlaps" if options.legacy_layer_fits else "full_softest_q_layer"
                ),
                "reference_thickness_km": REFERENCE_THICKNESS_KM,
                "thickness_scale": scale,
                "paper_Delta": sum(model.ratios),
                "paper_kelvin_viscosities_Pa_s": json.dumps(model.viscosities),
                "local_kelvin_viscosities_Pa_s": json.dumps(local.viscosities),
                "kelvin_times_years": json.dumps(
                    [
                        eta * ratio / MU0 / YEAR
                        for eta, ratio in zip(local.viscosities, local.ratios)
                    ]
                ),
            }

    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(products[0], list(fits.values()))
    write_csv(
        products[1],
        [
            asdict(interval)
            | {"thickness_km": interval.depth_bottom_km - interval.depth_top_km}
            | fits[model.name, interval.q_mu, interval.depth_bottom_km - interval.depth_top_km]
            for interval in intervals
            for model in MODELS
        ],
    )
    sources = [Path(__file__).resolve()] + [
        SOLID_EARTH_MODEL_PROFILE_DESCRIPTIONS_ROOT_PATH / component / f"{name}.json"
        for component, names in (
            ("attenuation", options.attenuation),
            ("viscous", options.viscosity),
        )
        for name in names
    ]
    provenance = {
        "sources_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "models": [asdict(model) for model in MODELS],
        "layer_selection": "all overlaps" if options.legacy_layer_fits else "full softest Q layer",
        "reference_thickness_km": REFERENCE_THICKNESS_KM,
        "thickness_correction": not options.legacy_layer_fits,
        "scaling": "eta_local=f*eta_paper; Delta_local=Delta_paper/f; Kelvin times unchanged.",
        "scientific_limits": [
            "Uniform shear stress; negligible transient creep outside the selected Q layer.",
            "Full Q-layer bounds can extend outside the named viscosity asthenosphere.",
            "Fixed mu0=64 GPa approximates Klein's depth-dependent elastic structure.",
            "Scenario ranges are not scientific confidence intervals.",
        ],
        "mu0_Pa": MU0,
        "tau_l_s": TAU_L,
        "tau_0_s": 1.0,
        "fit_years": fit_years,
        "samples": 101,
        "quadrature_nodes": len(GL_X),
        "alpha_bounds": ALPHA_BOUNDS,
        "year_s": YEAR,
        "interpretation": "All scenarios retained; sigma_alpha is formal local fit uncertainty.",
    }
    plot_results(products[3], intervals, fits, fit_years)
    provenance["products_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in products[:2]
    }
    products[2].write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    for path in products:

        print(path)


def main() -> None:
    """
    Select profiles and export the depth-resolved alpha fits and figure.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--attenuation", nargs="+", default=["PREM", "Resovsky"])
    parser.add_argument("--viscosity", nargs="+", default=["VM7", "VM5a"])
    parser.add_argument("--data-output", type=Path)
    parser.add_argument("--figure-output", type=Path)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--legacy-layer-fits",
        action="store_true",
        help=(
            "Fit all original layer intersections without thickness scaling; "
            "Klein pairings corrected."
        ),
    )
    parser.add_argument(
        "--fit-years", type=float, nargs=2, default=FIT_YEARS, metavar=("MIN", "MAX")
    )
    options = parser.parse_args()

    if not all(np.isfinite(value) for value in options.fit_years) or not (
        0 < options.fit_years[0] < options.fit_years[1]
    ):

        parser.error("Fit years must be finite, positive and strictly increasing.")

    select_intervals = intersect_profiles if options.legacy_layer_fits else softest_intervals
    intervals = [
        interval
        for viscosity in dict.fromkeys(options.viscosity)
        for attenuation in dict.fromkeys(options.attenuation)
        for interval in select_intervals(viscosity, attenuation)
    ]
    export_results(options, intervals)


if __name__ == "__main__":

    main()
