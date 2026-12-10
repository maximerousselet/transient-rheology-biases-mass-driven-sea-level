"""
Plots normalized complex compliance by depth and by period from saved rheological profiles.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = [
    "PROFILE_PANEL_ASPECT",
    "ModulusLayer",
    "main_layer",
    "read_modulus_layers",
    "layer_regions",
    "compliance_at_period",
    "depth_compliance",
    "shade_modulus_regions",
    "label_modulus_regions",
    "label_physical_region",
    "phase_lag_years",
    "plot_modulus_depth",
    "midpoint_compliance",
    "plot_modulus_period",
]

PROFILE_PANEL_ASPECT = 1.65

MAIN_LAYERS = ("Crust", "Lithosphere", "Asthenosphere", "Upper mantle", "Lower mantle")


@dataclass(frozen=True)
class ModulusLayer:
    """
    Holds increasing depth/period axes and the dimensionless reciprocal shear-modulus ratio.
    """

    name: str
    main: str
    depth_km: np.ndarray
    periods_years: np.ndarray
    compliance: np.ndarray


def main_layer(name: str) -> str:
    """
    Groups ALNA's combined source labels, giving crust and rheological regions precedence.
    """

    labels = name.upper().split("___")

    if any(label.startswith("CRUST") for label in labels):

        return "Crust"

    if "ASTHENOSPHERE" in labels:

        return "Asthenosphere"

    if "LITHOSPHERE" in labels:

        return "Lithosphere"

    if any(label.startswith("LOWER-MANTLE") for label in labels):

        return "Lower mantle"

    if any(label.startswith(("UPPER-MANTLE", "MANTLE-TRANSITION")) for label in labels):

        return "Upper mantle"

    raise ValueError(f"Unrecognized saved main-layer labels: {name}.")


def read_modulus_layers(directory: Path) -> tuple[ModulusLayer, ...]:
    """
    Inverts saved mu_complex/mu_0 without changing the scientific archives.
    """

    layers = []

    for path in sorted(directory.glob("modulus-layer-*.npz")):

        with np.load(path, allow_pickle=False) as archive:

            name = str(archive["layer"])
            depth = np.asarray(archive["depth_m"], dtype=float) / 1000
            periods = np.asarray(archive["periods_years"], dtype=float)
            ratio = np.asarray(archive["mu_over_mu0"], dtype=np.complex128)

        if (
            depth.ndim != 1
            or periods.ndim != 1
            or len(depth) < 2
            or len(periods) < 2
            or ratio.shape != (len(periods), len(depth))
        ):

            raise ValueError(f"Invalid saved modulus dimensions: {path}.")

        if (
            not np.isfinite(depth).all()
            or not np.isfinite(periods).all()
            or not np.isfinite(ratio).all()
            or np.any(periods <= 0)
            or np.any(ratio == 0)
        ):

            raise ValueError(f"Invalid saved modulus values: {path}.")

        depth_order = np.argsort(depth)
        period_order = np.argsort(periods)
        depth = depth[depth_order]
        periods = periods[period_order]

        if np.any(np.diff(depth) <= 0) or np.any(np.diff(periods) <= 0):

            raise ValueError("Modulus coordinates must be unique within each saved layer.")

        layers.append(
            ModulusLayer(
                name,
                main_layer(name),
                depth,
                periods,
                1 / ratio[np.ix_(period_order, depth_order)],
            )
        )

    if not layers:

        raise ValueError("No saved modulus profiles found for this rheological model.")

    return tuple(sorted(layers, key=lambda layer: layer.depth_km[0]))


def layer_regions(layers: tuple[ModulusLayer, ...]) -> dict[str, tuple[float, float]]:
    """
    Resolves contiguous main-layer depth intervals from the actual saved model.
    """

    regions = {}

    for main in MAIN_LAYERS:

        members = [layer for layer in layers if layer.main == main]

        if not members:

            raise ValueError(f"Saved modulus profiles lack the {main} region.")

        for previous, following in zip(members, members[1:]):

            if not np.isclose(previous.depth_km[-1], following.depth_km[0]):

                raise ValueError(f"Saved {main} region is not contiguous.")

        regions[main] = (float(members[0].depth_km[0]), float(members[-1].depth_km[-1]))

    return regions


def compliance_at_period(layer: ModulusLayer, period: float) -> np.ndarray:
    """
    Interpolates complex compliance linearly in log period, without extrapolation.
    """

    if not layer.periods_years[0] <= period <= layer.periods_years[-1]:

        raise ValueError("Requested period lies outside the saved modulus range.")

    return np.array(
        [
            np.interp(np.log10(period), np.log10(layer.periods_years), column)
            for column in layer.compliance.T
        ]
    )


def depth_compliance(
    layers: tuple[ModulusLayer, ...], period: float
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """
    Joins both one-sided interface values horizontally without smoothing physical jumps.
    """

    profiles = []

    for index, layer in enumerate(layers):

        values = compliance_at_period(layer, period)
        depth = layer.depth_km

        if index + 1 < len(layers) and np.isclose(depth[-1], layers[index + 1].depth_km[0]):

            values = np.append(values, compliance_at_period(layers[index + 1], period)[0])
            depth = np.append(depth, depth[-1])

        profiles.append((depth, values))

    return tuple(profiles)


def shade_modulus_regions(axis: Axes, layers: tuple[ModulusLayer, ...]) -> None:
    """
    Shades actual rheological regions neutrally, emphasizing the configured asthenosphere.
    """

    for name, (top, bottom) in layer_regions(layers).items():

        axis.axhspan(top, bottom, color="0.9" if name == "Asthenosphere" else "0.97", zorder=-2)


def label_modulus_regions(
    axis: Axes, layers: tuple[ModulusLayer, ...], gap_end: float = 1.5
) -> None:
    """
    Labels saved physical regions with the same names and styling as the radial figure.
    """

    for name, (top, bottom) in layer_regions(layers).items():

        label_physical_region(axis, name, top, bottom, gap_end)


def label_physical_region(
    axis: Axes, name: str, top: float, bottom: float, gap_end: float = 1.5
) -> None:
    """
    Uses one physical-region label style across radial and compliance figures.
    """

    axis.plot(
        [1, gap_end],
        [bottom, bottom],
        transform=axis.get_yaxis_transform(),
        color="0.6",
        linestyle="--",
        linewidth=0.7,
        clip_on=False,
    )
    axis.text(
        (1 + gap_end) / 2,
        (top + bottom) / 2,
        name,
        transform=axis.get_yaxis_transform(),
        ha="center",
        va="bottom" if name == "Crust" else "center",
        fontsize=11,
        fontstyle="italic",
    )


def phase_lag_years(compliance: np.ndarray, periods: float | np.ndarray) -> np.ndarray:
    """
    Converts the principal compliance phase to signed delay for exp(+i omega t).
    """

    return -np.angle(compliance) * periods / (2 * np.pi)


def plot_modulus_depth(layers: tuple[ModulusLayer, ...], model: str) -> Figure:
    """
    Shows magnitude and phase delay versus depth at 10, 100 and 1000 Julian years.
    """

    regions = layer_regions(layers)
    figure, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

    for index, period in enumerate((10.0, 100.0, 1000.0)):

        for layer_index, (depth, values) in enumerate(depth_compliance(layers, period)):

            axes[0].plot(
                np.abs(values),
                depth,
                color=f"C{index}",
                label=f"{period:g} yr" if layer_index == 0 else None,
            )
            axes[1].plot(phase_lag_years(values, period), depth, color=f"C{index}")

    for index, (name, (top, bottom)) in enumerate(regions.items()):

        for axis in axes:

            axis.axhspan(top, bottom, color=f"C{index + 3}", alpha=0.08)
            axis.axhline(bottom, color="0.65", linewidth=0.6)

        axes[1].text(
            0.58 if name == "Lithosphere" else 0.98,
            (top + bottom) / 2,
            name,
            transform=axes[1].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
        )

    axes[0].set_xscale("log")
    axes[0].set_ylim(max(bottom for _, bottom in regions.values()), 0)
    axes[0].set_ylabel("Depth (km)")
    axes[0].set_xlabel(r"Magnitude $|\mu_0/\mu^*|$")
    axes[1].set_xlabel("Phase lag (yr)")
    axes[0].legend(title="Period")
    figure.set_label(model)
    figure.suptitle(r"Complex modulus ratio $\mu_0/\mu^*$ by depth")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def midpoint_compliance(
    layers: tuple[ModulusLayer, ...], main: str, depth: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolates at the main-layer midpoint without crossing a saved sublayer discontinuity.
    """

    for layer in layers:

        if layer.main == main and layer.depth_km[0] <= depth <= layer.depth_km[-1]:

            values = np.array([np.interp(depth, layer.depth_km, row) for row in layer.compliance])
            return layer.periods_years, values

    raise ValueError(f"Saved profiles do not cover the midpoint of {main}.")


def plot_modulus_period(layers: tuple[ModulusLayer, ...], model: str) -> Figure:
    """
    Shows magnitude above phase delay at the midpoint depth of each main layer.
    """

    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    for index, (main, (top, bottom)) in enumerate(layer_regions(layers).items()):

        depth = (top + bottom) / 2
        periods, values = midpoint_compliance(layers, main, depth)
        label = f"{main}: {depth:g} km"
        axes[0].loglog(periods, np.abs(values), color=f"C{index}", label=label)
        axes[1].loglog(periods, phase_lag_years(values, periods), color=f"C{index}")

    for axis in axes:

        axis.grid(True, which="major", color="0.75", linewidth=0.7)
        axis.grid(True, which="minor", color="0.88", linewidth=0.4)
        axis.set_axisbelow(True)

    axes[0].set_ylabel(r"Magnitude $|\mu_0/\mu|$")
    axes[1].set_ylabel("Phase lag (yr)")
    axes[1].set_xlabel("Period (Julian years)")
    axes[0].legend(fontsize=9)
    figure.set_label(model)
    figure.suptitle(r"Complex modulus ratio $\mu_0/\mu$ at main-layer midpoints")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure
