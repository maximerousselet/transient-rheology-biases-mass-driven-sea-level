"""
Draws manuscript rheology distributions and complex responses with the reviewed categorical colors.
"""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .love_numbers import degree_response
from .modulus import (
    PROFILE_PANEL_ASPECT,
    ModulusLayer,
    depth_compliance,
    label_modulus_regions,
    phase_lag_years,
    shade_modulus_regions,
)
from .tidal_comparison import draw_tidal_comparison

__all__ = [
    "FIGURE_FOUR_TITLES",
    "FAMILY_COLORS",
    "FAMILY_LABELS",
    "PROFILE_COLORS",
    "distribution",
    "plot_rheology_distributions",
    "draw_rheology_distribution",
    "plot_processing_distributions",
    "plot_conditional_sensitivity",
    "draw_conditional_sensitivity",
    "plot_manuscript_load_factor",
    "plot_compliance_families",
    "label_compliance_period",
    "plot_love_envelope",
    "draw_love_comparison",
]

FIGURE_FOUR_TITLES = {
    "4A": "A. Sensitivity of 2003-2022 GRACE-derived ocean mass trends to model parameters",
    "4B": "B. Impact of solid Earth rheology on (2003 - 2022)\nGRACE-derived ocean mass trend",
}

FAMILY_COLORS = {
    "Elastic": "#444444",
    "Maxwell": "#663399",
    "Transient": "#00A6D6",
    "Combined": "#C7302B",
}
PROFILE_COLORS = ("#C7302B", "#332288", "#EE7733", "#44AA99", "#AA4499")
FAMILY_LABELS = {
    "Elastic": "elastic",
    "Maxwell": "steady-state",
    "Transient": "transient",
    "Combined": "combined",
}

STAGE_LABELS = (
    "Initial signal",
    "With pole tide\ncorrection",
    "Anelasticity\nre-estimation",
    "With degree 1\ninversion",
    "With leakage\ncorrection",
)


def draw_love_comparison(axes: Sequence[Axes], comparison: xr.Dataset | None) -> None:
    """
    Draws supplied numerical samples and explicitly supplied integrated observations.
    """

    if comparison is None:

        return

    periods, values, elastic = degree_response(comparison, 2, "potential")

    if elastic == 0:

        raise ValueError("The comparison requires a nonzero matched elastic Love number.")

    observations = comparison.attrs.get("tidal_observations")
    draw_tidal_comparison(
        axes,
        periods,
        values / elastic,
        r"Tidal rheology ($\alpha = 0.26$)",
        observations=None if observations is None else np.asarray(observations, dtype=float),
        observation_elastic_k2=float(comparison.attrs.get("observation_elastic_k2", 1.0)),
    )


def plot_love_envelope(
    responses: Sequence[xr.Dataset],
    reference: xr.Dataset,
    comparison: xr.Dataset | None = None,
) -> Figure:
    """
    Shows elastically normalized degree-two responses and the explicitly supplied envelope.
    """

    if not responses:

        raise ValueError("Love-number extrema require a nonempty declared model ensemble.")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    for boundary, color, label in (
        ("potential", FAMILY_COLORS["Combined"], r"$k_2/k_2^{el}$"),
        ("load", FAMILY_COLORS["Elastic"], r"$k'_2/k_2^{\prime el}$"),
    ):

        periods, values, elastic = degree_response(reference, 2, boundary)
        samples = [degree_response(response, 2, boundary) for response in responses]

        if any(not np.array_equal(sample[0], periods) for sample in samples):

            raise ValueError("Envelope models require exactly the reference degree-two periods.")

        if elastic == 0 or any(sample[2] == 0 for sample in samples):

            raise ValueError("Normalized Love numbers require nonzero elastic denominators.")

        values = values / elastic
        ensemble = np.stack([sample[1] / sample[2] for sample in samples])

        if max(0.01, float(periods[0])) >= min(100.0, float(periods[-1])):

            raise ValueError("S3 requires supported periods within 0.01–100 years.")

        periods = np.unique(np.clip(periods, max(0.01, periods[0]), min(100, periods[-1])))
        values = np.interp(np.log(periods), np.log(samples[0][0]), values)
        ensemble = np.stack(
            [np.interp(np.log(periods), np.log(samples[0][0]), row) for row in ensemble]
        )

        for axis, part in zip(axes, (np.real, np.imag), strict=True):

            axis.fill_between(
                periods,
                part(ensemble).min(axis=0),
                part(ensemble).max(axis=0),
                color=color,
                alpha=0.15,
            )
            axis.semilogx(periods, part(values), color=color, label=label)

    draw_love_comparison(axes, comparison)

    for axis in axes:

        axis.set_xlim(0.01, 100)
        axis.set_xlabel("Forcing period (yr)")
        axis.set_ylabel("Normalized Love number")
        axis.set_title(
            "A. Real part" if axis is axes[0] else "B. Imaginary part",
            loc="left",
            fontweight="bold",
        )
        axis.grid(alpha=0.2)

    axes[0].legend(frameon=False, fontsize=8)

    return figure


def distribution(
    axis: Axes, values: np.ndarray, position: float, color: str, width: float = 0.7
) -> None:
    """
    Draws a right half-violin with a filled boxplot and full-range whiskers.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:

        return

    if len(values) > 1 and np.ptp(values) > 1e-12:

        parts = axis.violinplot(
            [values],
            positions=[position],
            widths=width,
            points=100,
            showmeans=False,
            showextrema=False,
            side="high",
        )

        bodies = parts["bodies"]

        if not isinstance(bodies, list):

            raise TypeError("Expected a list of violin bodies.")

        for body in bodies:

            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.25)

    properties = {"color": color, "linewidth": 1.5}
    axis.boxplot(
        values,
        positions=[position],
        widths=min(width * 0.4, 0.15),
        showfliers=False,
        whis=(0, 100),
        patch_artist=True,
        manage_ticks=False,
        boxprops={**properties, "facecolor": color, "alpha": 0.6},
        medianprops=properties,
        whiskerprops=properties,
        capprops=properties,
    )


def plot_rheology_distributions(
    ensemble: xr.Dataset, title: str, references: Mapping[str, np.ndarray] | None = None
) -> Figure:
    """
    Compares final-load trends across physical component families without inventing references.
    """

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")

    draw_rheology_distribution(axis, ensemble, references)
    axis.set_title(title, loc="left", fontweight="bold")
    return figure


def draw_rheology_distribution(
    axis: Axes, ensemble: xr.Dataset, references: Mapping[str, np.ndarray] | None = None
) -> None:
    """
    Draws the manuscript statistics on a supplied panel.
    """

    labels = []

    for index, (family, color) in enumerate(FAMILY_COLORS.items()):

        values = ensemble.trend.sel(stage="after_leakage_correction_load").where(
            ensemble.family == family, drop=True
        )
        distribution(axis, values.values, index, color)

        if references is not None and family in references:

            axis.plot(
                index,
                references[family][-1],
                "*",
                color=FAMILY_COLORS["Combined"],
                markersize=12,
            )

        labels.append(FAMILY_LABELS[family].capitalize())

        if not np.isfinite(values).any():

            axis.text(
                index,
                0.04,
                "Distribution\nunavailable",
                transform=axis.get_xaxis_transform(),
                ha="center",
                fontsize=8,
            )

    axis.set_xticks(range(4), labels, rotation=45, ha="right")
    axis.set_ylabel("Barystatic GMSL trend (mm/yr)")
    axis.set_xlim(-0.3, 3.7)
    axis.set_ylim(min(2.0, axis.get_ylim()[0]), max(2.9, axis.get_ylim()[1]))
    axis.grid(alpha=0.3)
    axis.tick_params(which="both", direction="inout")

    if references:

        axis.plot([], [], "*", color=FAMILY_COLORS["Combined"], label="reference model")
        axis.legend(frameon=False, loc="upper left")


def plot_processing_distributions(
    ensemble: xr.Dataset, title: str, references: Mapping[str, np.ndarray] | None = None
) -> Figure:
    """
    Shows five saved processing stages for each physical rheology family.
    """

    figure, axes = plt.subplots(
        4, 1, figsize=(11, 12), sharex=True, sharey=True, layout="constrained"
    )

    for panel, (axis, (family, color)) in enumerate(zip(axes, FAMILY_COLORS.items(), strict=True)):

        for index, stage in enumerate(ensemble.stage.values):

            distribution(
                axis,
                ensemble.trend.where(ensemble.family == family, drop=True).sel(stage=stage).values,
                index,
                color,
            )

        if references is not None and family in references:

            axis.plot(
                range(5),
                references[family],
                "*",
                color=FAMILY_COLORS["Combined"],
                markersize=11,
                label="Reference model",
            )

            if panel == 0:

                axis.legend(frameon=False)

        axis.set_title(
            f"{chr(65 + panel)}. {FAMILY_LABELS[family].capitalize()} rheology",
            loc="left",
            fontweight="bold",
        )
        axis.set_ylabel("Barystatic GMSL\ntrend (mm/yr)")
        axis.grid(axis="y", alpha=0.2)

    values = np.concatenate(
        [ensemble.trend.values.reshape(-1)]
        + [np.asarray(value).reshape(-1) for value in (references or {}).values()]
    )
    finite = values[np.isfinite(values)]
    lower = min(1.8, float(finite.min()) - 0.05)
    upper = max(2.7, float(finite.max()) + 0.05)
    axes[0].set_ylim(lower, upper)
    axes[0].set_yticks(np.arange(np.floor(lower * 5) / 5, upper, 0.2))
    axes[-1].set_xticks(range(5), STAGE_LABELS)
    figure.suptitle(title, fontweight="bold")

    return figure


def plot_conditional_sensitivity(
    spreads: Mapping[str, Mapping[str, np.ndarray]], title: str
) -> Figure:
    """
    Draws conditional population standard deviations, with completed-group counts.
    """

    figure, axis = plt.subplots(figsize=(13, 5), layout="constrained")

    draw_conditional_sensitivity(axis, spreads)
    axis.set_title(title, loc="left", fontweight="bold")
    return figure


def draw_conditional_sensitivity(
    axis: Axes, spreads: Mapping[str, Mapping[str, np.ndarray]]
) -> None:
    """
    Draws the manuscript statistics on a supplied panel.
    """

    labels = list(dict.fromkeys(label for group in spreads.values() for label in group))
    labels = [
        label for label in labels if any(len(group.get(label, [])) for group in spreads.values())
    ]
    combined = spreads.get("Combined", {})
    labels.sort(
        key=lambda label: (
            -float(np.max(combined[label])) if len(combined.get(label, [])) else 0.0,
            label,
        )
    )

    for index, label in enumerate(labels):

        families = [
            family for family in FAMILY_COLORS if len(spreads.get(family, {}).get(label, []))
        ]
        offsets = np.linspace(-0.5, 0.5, len(families) + 2)[1:-1]

        for family, offset in zip(families, offsets, strict=True):

            distribution(
                axis,
                spreads[family][label],
                index + offset,
                FAMILY_COLORS[family],
                0.25,
            )

    for family, color in FAMILY_COLORS.items():

        axis.plot(
            [],
            [],
            color=color,
            linewidth=3,
            label=FAMILY_LABELS[family].capitalize()
            + ("" if family == "Elastic" else "\nanelasticity"),
        )

    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_ylabel("Impact on the barystatic GMSL trend (mm/yr)")
    axis.set_ylim(0, max(0.04, axis.get_ylim()[1]))
    axis.grid(alpha=0.3)
    axis.tick_params(which="both", direction="inout")
    axis.legend(title="Rheology", frameon=False, loc="upper right", fontsize=9)


def plot_manuscript_load_factor(response: xr.Dataset, degrees: Sequence[int]) -> Figure:
    """
    Shows magnitude and phase lag in years, requiring every requested harmonic degree.
    """

    available = set(response.degree.values) & set(response.elastic_degree.values)

    if not degrees or not set(degrees).issubset(available):

        raise ValueError("All requested manuscript load-factor degrees must be available.")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    for degree, color in zip(degrees, PROFILE_COLORS * len(degrees), strict=False):

        periods, values, elastic = degree_response(response, degree, "load")

        if np.any(1 + values == 0) or 1 + elastic == 0:

            raise ValueError("Load factor must have finite nonzero numerator and denominator.")

        factor = (1 + elastic) / (1 + values)
        axes[0].semilogx(periods, abs(factor), color=color, label=f"n={degree}")
        axes[1].loglog(periods, phase_lag_years(factor, periods), color=color, label=f"n={degree}")

    for axis, label in zip(axes, ("Magnitude", "Phase lag (yr)"), strict=True):

        axis.set_xlabel("Forcing period (yr)")
        axis.set_ylabel(label)
        axis.set_title(f"{'A' if axis is axes[0] else 'B'}. {label}", loc="left", fontweight="bold")
        axis.grid(alpha=0.2)

    axes[0].legend(frameon=False, title="Harmonic degree")

    figure.suptitle(r"$(1+k_n^{\prime el})/(1+k'_n)$")
    return figure


def label_compliance_period(
    axes: Sequence[Axes], layers: tuple[ModulusLayer, ...], period: float
) -> None:
    """
    Places region labels and the forcing period in the gap between paired compliance panels.
    """

    left_bounds = axes[0].get_position()
    right_bounds = axes[1].get_position()
    gap_end = 1 + (right_bounds.x0 - left_bounds.x1) / left_bounds.width
    label_modulus_regions(axes[0], layers, gap_end)
    axes[1].text(
        (1 + gap_end) / 2,
        0.5,
        f"T = {period:g} yr",
        fontsize=12,
        transform=axes[0].transAxes,
        ha="center",
        va="center",
        fontweight="bold",
    )


def plot_compliance_families(
    models: Mapping[str, tuple[ModulusLayer, ...]],
    periods: Sequence[float] = (10, 100, 1000),
) -> Figure:
    """
    Compares reciprocal modulus magnitude and phase lag at supported periods without extrapolation.
    """

    if not models or not periods:

        raise ValueError("Compliance comparisons require models and supported periods.")

    figure, axes = plt.subplots(
        len(periods),
        2,
        figsize=(
            8,
            8
            * 0.71
            / 2.5
            * PROFILE_PANEL_ASPECT
            * (len(periods) + 0.16 * (len(periods) - 1))
            / 0.91,
        ),
        squeeze=False,
    )

    figure.subplots_adjust(left=0.1, right=0.81, bottom=0.06, top=0.97, wspace=0.7, hspace=0.16)

    for axis in axes[1:, 0]:

        axis.sharex(axes[0, 0])

    for row, period in enumerate(periods):

        for family, layers in models.items():

            for index, (depth, compliance) in enumerate(depth_compliance(layers, period)):

                style = {
                    "color": FAMILY_COLORS[family],
                    "label": FAMILY_LABELS[family].capitalize() if index == 0 else None,
                }
                axes[row, 0].plot(abs(compliance), depth, **style)
                axes[row, 1].plot(phase_lag_years(compliance, period), depth, **style)

        for column, label in enumerate((r"$|\mu_0/\mu|$", "Phase lag (yr)")):

            axis = axes[row, column]

            shade_modulus_regions(axis, next(iter(models.values())))

            axis.set_ylim(
                max(float(layer.depth_km.max()) for layers in models.values() for layer in layers),
                0,
            )
            axis.set_xlabel(label if row == len(periods) - 1 else "")
            axis.set_ylabel("Depth (km)" if column == 0 else "")
            axis.tick_params(labelleft=column == 0, labelbottom=True)
            axis.set_title(chr(65 + 2 * row + column) + ".", loc="left", fontweight="bold")
            axis.set_box_aspect(PROFILE_PANEL_ASPECT)
            axis.grid(False)
            axis.tick_params(which="both", direction="inout")

        label_compliance_period(axes[row], next(iter(models.values())), period)

    axes[0, 0].set_xticks(
        sorted(
            {
                tick
                for tick in axes[0, 0].get_xticks()
                if axes[0, 0].get_xlim()[0] <= tick <= axes[0, 0].get_xlim()[1]
            }
            | {1, 2, 3}
        )
    )
    axes[0, 0].legend(loc="center right", frameon=False)

    return figure
