"""
Shows distinct physical radial profiles on the manuscript's two-panel, dual-axis layout.
"""

import re
from collections.abc import Mapping
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .modulus import PROFILE_PANEL_ASPECT, label_physical_region, main_layer
from .rheology import PROFILE_COLORS

__all__ = [
    "PhysicalLayers",
    "profile_signature",
    "distinct_profiles",
    "shade_physical_regions",
    "plot_radial_profiles",
    "plot_asthenosphere_variations",
]

type PhysicalLayers = tuple[tuple[str, np.ndarray, dict[str, np.ndarray]], ...]


def profile_signature(depth: np.ndarray, values: np.ndarray) -> bytes:
    """
    Identifies equivalent sampled polylines without removing physical discontinuities.
    """

    # Collapse redundant collinear samples; keep both sides of physical jumps.
    points: list[int] = []

    for index, sample in enumerate(values):

        if points and depth[index] == depth[points[-1]] and sample == values[points[-1]]:

            continue

        while len(points) >= 2:

            first, second = points[-2], points[-1]

            if not np.isfinite(values[[first, second, index]]).all():

                break

            cross = (sample - values[first]) * (depth[second] - depth[first]) - (
                values[second] - values[first]
            ) * (depth[index] - depth[first])
            scale = max(1.0, abs(sample), abs(values[first]), abs(values[second]))

            if abs(cross) > 1e-10 * scale:

                break

            points.pop()

        points.append(index)

    canonical = np.column_stack((depth[points], values[points]))
    return canonical.tobytes()


def distinct_profiles(
    models: Mapping[str, PhysicalLayers], variable: str
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Deduplicates physical depth/value curves while retaining common source model labels.
    """

    groups: dict[bytes, tuple[list[str], np.ndarray, np.ndarray]] = {}

    for name, layers in models.items():

        depth = np.concatenate([depth for unused_name, depth, unused_values in layers])
        values = np.concatenate([values[variable] for unused_name, unused_depth, values in layers])
        signature = profile_signature(depth, values)

        if signature in groups:

            groups[signature][0].append(name)

        else:

            groups[signature] = ([name], depth, values)

    result = []

    for names, depth, values in groups.values():

        omitted = ("elastic", "viscous") if variable == "q_mu" else ("elastic", "transient")
        names = [name for name in names if name.split("-")[0] not in omitted] or names
        tokens = names[0].split("-")
        common = [
            token
            for token in tokens
            if all(token in name.split("-") for name in names)
            and token.lower()
            not in (
                "elastic",
                "maxwell",
                "viscous",
                "transient",
                "combined",
                "two_layer",
            )
            and not (token[:1] in ("a", "m") and token[1:].isdigit())
        ]
        result.append(("-".join(common) or names[0], depth, values))

    return result


def shade_physical_regions(axis: Axes, layers: PhysicalLayers, labels: bool = True) -> None:
    """
    Marks only the five physical regions, without exposing numerical sublayer boundaries.
    """

    regions: dict[str, tuple[float, float]] = {}

    for name, depth, unused_values in layers:

        region = main_layer(name)
        top, bottom = regions.get(region, (float(depth.min()), float(depth.max())))
        regions[region] = (
            min(top, float(depth.min())),
            max(bottom, float(depth.max())),
        )

    for name, (top, bottom) in regions.items():

        axis.axhspan(top, bottom, color="0.9" if name == "Asthenosphere" else "0.97", zorder=-2)
        axis.axhline(bottom, color="0.7", linewidth=0.6, zorder=-1)

        if not labels:

            continue

        label_physical_region(axis, name, top, bottom)


def plot_asthenosphere_variations(axis: Axes, models: Mapping[str, PhysicalLayers]) -> None:
    """
    Marks weak-asthenosphere variants only over their saved physical depth intervals.
    """

    weak_layers = {
        name: tuple(layer for layer in layers if main_layer(layer[0]) == "Asthenosphere")
        for name, layers in models.items()
        if re.search(r"(?:^|-)\d+e19(?:-|$)", name)
    }

    labeled_viscosities: set[float] = set()

    for name, depth, unused_values in distinct_profiles(weak_layers, "eta_pa_s"):

        variation = re.search(r"(?:^|-)(\d+e19)(?:-|$)", name)

        if variation is None:

            raise ValueError(f"Missing weak-asthenosphere value in profile: {name}.")

        viscosity = float(variation[1])
        label = rf"Asthenosphere ${viscosity / 1e19:g} \times 10^{{19}}$ Pa.s"
        axis.plot(
            [viscosity] * 2,
            [float(depth.min()), float(depth.max())],
            color="#C7302B",
            linestyle="--",
            linewidth=2.6,
            zorder=5,
            label=label if viscosity not in labeled_viscosities else "_nolegend_",
        )
        labeled_viscosities.add(viscosity)


def plot_radial_profiles(models: Mapping[str, PhysicalLayers]) -> Figure:
    """
    Combines attenuation and modulus on twin x axes beside all distinct viscosity profiles.
    """

    if not models:

        raise ValueError("Radial profiles require at least one physical model.")

    figure, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.1, top=0.82, wspace=0.5)
    modulus_axis = axes[0].twiny()

    for axis, variable, scale in (
        (axes[0], "q_mu", 1),
        (modulus_axis, "mu_pa", 1e-9),
        (axes[1], "eta_pa_s", 1),
    ):

        selected = {
            name: layers
            for name, layers in models.items()
            if variable != "eta_pa_s" or re.search(r"(?:^|-)\d+e19(?:-|$)", name) is None
        }

        for index, (name, depth, values) in enumerate(distinct_profiles(selected, variable)):

            reference = any(token in name.lower() for token in ("vm7", "resovsky"))

            axis.plot(
                values * scale,
                depth,
                color=(
                    "black"
                    if variable == "mu_pa"
                    else ("#C7302B" if reference else PROFILE_COLORS[1 + index % 4])
                ),
                linestyle="--" if variable == "mu_pa" else "-",
                label=(
                    (r"$\mu_0$" if index == 0 else None)
                    if variable == "mu_pa"
                    else fill(name.replace("-unchanged", ""), 22)
                ),
                linewidth=2.6 if reference else 1.7,
                zorder=4 if reference else 2,
            )

        if variable == "eta_pa_s":

            plot_asthenosphere_variations(axis, models)

        axis.grid(False)
        axis.tick_params(which="both", direction="inout")
        title = {
            "q_mu": "Attenuation",
            "eta_pa_s": "Steady-state viscosity",
            "mu_pa": "Elastic shear modulus",
        }[variable]
        legend = axis.legend(
            loc="lower left" if variable == "mu_pa" else "center left",
            frameon=False,
            fontsize=9,
            title=title,
        )
        legend.get_title().set_fontstyle("italic")

    shade_physical_regions(axes[0], next(iter(models.values())))
    shade_physical_regions(axes[1], next(iter(models.values())), labels=False)

    axes[0].set_ylabel("Depth (km)")
    axes[0].set_ylim(
        max(float(depth.max()) for layers in models.values() for _, depth, _ in layers),
        0,
    )

    for axis in axes:

        axis.set_box_aspect(PROFILE_PANEL_ASPECT)

    modulus_axis.set_box_aspect(PROFILE_PANEL_ASPECT)
    axes[0].set_xlabel(r"$Q_\mu$")
    modulus_axis.set_xlabel(r"$\mu_0$ (GPa)")
    modulus_axis.set_xscale("log")
    modulus_axis.set_xticks([50, 100, 200], labels=["50", "100", "200"])
    modulus_axis.set_xticks([], minor=True)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\eta_m$ (Pa.s)")
    axes[0].set_title(
        r"A. Elastic shear modulus $\mu_0$ & attenuation $Q_\mu$",
        loc="left",
        fontweight="bold",
        y=1.08,
        fontsize=11,
    )
    axes[1].set_title(
        r"B. Long-term viscosity $\eta_m$",
        loc="left",
        fontweight="bold",
        y=1.08,
        fontsize=11,
    )
    return figure
