"""
Expands load-pipeline profile axes into existing explicit ALNA study recipes.
"""

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np

from .constants import generate_degree_tab
from .study_records import (
    AlnaRecipe,
    Components,
    ElasticRecipe,
    Parameter,
    Profiles,
    Rheology,
    file_ref,
)

type Scope = Literal["test", "intermediate", "full"]

DEFAULT_USE_ADIMENSIONALIZATION_TAU_0 = False
MANTLE_UPPER_TIME_SECONDS = 1e5 * 365.25 * 86400

MANTLE_ALPHAS = (0.12, 0.14)

__all__ = [
    "Scope",
    "DEFAULT_USE_ADIMENSIONALIZATION_TAU_0",
    "MANTLE_ALPHAS",
    "MANTLE_UPPER_TIME_SECONDS",
    "REFERENCE_MANTLE_ALPHAS",
    "REFERENCE_ASTHENOSPHERE_ALPHA",
    "RheologyAxes",
    "RHEOLOGY_AXES",
    "ASTHENOSPHERE_ALPHAS",
    "ASTHENOSPHERE_DELTAS",
    "INTERMEDIATE_ASTHENOSPHERE_ALPHAS",
    "INTERMEDIATE_ASTHENOSPHERE_DELTAS",
    "INTERMEDIATE_MANTLE_ALPHAS",
    "TransientPacket",
    "packets",
    "build_recipe",
    "reference_recipe",
]


@dataclass(frozen=True)
class RheologyAxes:
    """
    Declares the selectable physical axes independently of recipe expansion.
    """

    attenuations: tuple[str, ...]
    viscosities: tuple[str, ...]
    overrides: tuple[float | None, ...]


RHEOLOGY_AXES = {
    "test": RheologyAxes(("PREM", "Resovsky"), ("VM7", "Caron"), (None, 3e19)),
    "intermediate": RheologyAxes(("PREM", "Resovsky"), ("VM7", "Caron"), (None, 3e19)),
    "full": RheologyAxes(
        ("PREM", "Resovsky"),
        ("VM7", "Lau", "Caron"),
        (None, 1e19, 3e19),
    ),
}
ASTHENOSPHERE_ALPHAS = (0.10, 0.15)
REFERENCE_ASTHENOSPHERE_ALPHA = 0.13
REFERENCE_MANTLE_ALPHAS = (0.13,)
INTERMEDIATE_ASTHENOSPHERE_ALPHAS = (0.10, 0.15)
INTERMEDIATE_ASTHENOSPHERE_DELTAS = (3.4, 15.0)
INTERMEDIATE_MANTLE_ALPHAS = (0.12, 0.14)
ASTHENOSPHERE_DELTAS = (3.4, 15.0, 5.0)


@dataclass(frozen=True)
class TransientPacket:
    """
    Carries one explicit asthenosphere/non-asthenosphere transient parameter selection.
    """

    name: str
    asthenosphere_alpha: float
    asthenosphere_delta: float
    mantle_alpha: float
    mantle_delta: float

    def reference_time(self, default: bool, uniform: bool | None, two_layer: bool | None) -> bool:
        """
        Resolves this packet's reference-time choice with the common setting as fallback.
        """

        choice = uniform if self.name == "uniform" else two_layer
        return default if choice is None else choice


def packets(scope: Scope) -> tuple[TransientPacket, ...]:
    """
    Expands the selected uniform or two-layer transient parameter packets.
    """

    uniform = TransientPacket("uniform", 0.15, 12.0, 0.15, 12.0)

    if scope == "test":

        return (uniform,)

    pairs = tuple(product(ASTHENOSPHERE_ALPHAS, ASTHENOSPHERE_DELTAS))
    selected_alphas = (
        INTERMEDIATE_ASTHENOSPHERE_ALPHAS if scope == "intermediate" else ASTHENOSPHERE_ALPHAS
    )
    selected_deltas = (
        INTERMEDIATE_ASTHENOSPHERE_DELTAS if scope == "intermediate" else ASTHENOSPHERE_DELTAS
    )
    selected_mantle = INTERMEDIATE_MANTLE_ALPHAS if scope == "intermediate" else MANTLE_ALPHAS
    return (
        *(
            TransientPacket(f"two_layer-a{index}-m{mantle_index}", alpha, delta, mantle, 0.0)
            for index, (alpha, delta) in enumerate(pairs)
            for mantle_index, mantle in enumerate(MANTLE_ALPHAS)
            if alpha in selected_alphas and delta in selected_deltas and mantle in selected_mantle
        ),
    )


def packet_parameters(packet: TransientPacket) -> tuple[Parameter, ...]:
    """
    Uses the shipped three-region transient profile's exact physical coefficient symbols.
    """

    regions = [
        ("ASTHENOSPHERE", packet.asthenosphere_alpha, packet.asthenosphere_delta),
        ("NON-ASTH-MANTLE", packet.mantle_alpha, packet.mantle_delta),
    ]

    return tuple(
        Parameter(f"{symbol}^{{{region}_0}}", value, "1")
        for region, alpha, delta in regions
        for symbol, value in ((r"\alpha", alpha), (r"\Delta", delta))
    ) + (
        Parameter(
            r"\tau_h^{NON-ASTH-MANTLE_0}",
            MANTLE_UPPER_TIME_SECONDS if packet.mantle_delta == 0 else 0.0,
            "s",
        ),
    )


def selected_profiles(root: Path, attenuation: str, viscous: str) -> Profiles:
    """
    Pins shipped profile bytes without generating or modifying profile descriptions.
    """

    names = (
        ("elastic", "PREM"),
        ("viscous", viscous),
        ("transient", "unif_asth_non_asth"),
        ("attenuation", attenuation),
    )
    references = {}

    for component, name in names:

        path = (root / component / f"{name}.json").resolve()
        references[component] = replace(
            file_ref(path, root, f"{component} profile"), path=str(path)
        )

    return Profiles(
        references["elastic"],
        references["viscous"],
        references["transient"],
        references["attenuation"],
    )


def build_rheologies(
    profile_root: Path,
    scope: Scope,
    use_adimensionalization_tau_0: bool = DEFAULT_USE_ADIMENSIONALIZATION_TAU_0,
    uniform_use_adimensionalization_tau_0: bool | None = None,
    two_layer_use_adimensionalization_tau_0: bool | None = None,
    transient_packets: tuple[TransientPacket, ...] | None = None,
) -> tuple[Rheology, ...]:
    """
    Expands full, transient-only and viscous-only axes, fixing inactive profiles once.
    """

    axes = RHEOLOGY_AXES[scope]
    choices = packets(scope) if transient_packets is None else transient_packets
    profiles_by_pair = {
        (attenuation, viscous): selected_profiles(profile_root, attenuation, viscous)
        for attenuation, viscous in product(axes.attenuations, axes.viscosities)
    }
    rows = []

    for attenuation, viscous, override, packet in product(
        axes.attenuations, axes.viscosities, axes.overrides, choices
    ):

        parameters = packet_parameters(packet)

        if override is not None:

            parameters += (Parameter(r"\eta_m^{MANTLE-ASTHENOSPHERE_0}", override, "Pa s"),)

        rows.append(
            Rheology(
                f"{attenuation}-{viscous}-"
                f"{'unchanged' if override is None else f'{override:.0e}'.replace('+', '')}-"
                f"{packet.name}",
                Components(
                    True,
                    True,
                    packet.reference_time(
                        use_adimensionalization_tau_0,
                        uniform_use_adimensionalization_tau_0,
                        two_layer_use_adimensionalization_tau_0,
                    ),
                ),
                parameters,
                "elastic",
                profiles_by_pair[attenuation, viscous],
                None,
            )
        )

    if scope == "test":

        return tuple(rows)

    rows.extend(
        Rheology(
            f"transient-{attenuation}-{packet.name}",
            Components(
                False,
                True,
                packet.reference_time(
                    use_adimensionalization_tau_0,
                    uniform_use_adimensionalization_tau_0,
                    two_layer_use_adimensionalization_tau_0,
                ),
            ),
            packet_parameters(packet),
            "elastic",
            profiles_by_pair[attenuation, "VM7"],
            None,
        )
        for attenuation, packet in product(axes.attenuations, choices)
    )
    rows.extend(
        Rheology(
            f"viscous-{viscous}-"
            f"{'unchanged' if override is None else f'{override:.0e}'.replace('+', '')}",
            Components(True, False),
            (
                ()
                if override is None
                else (Parameter(r"\eta_m^{MANTLE-ASTHENOSPHERE_0}", override, "Pa s"),)
            ),
            "elastic",
            profiles_by_pair["PREM", viscous],
            None,
        )
        for viscous, override in product(axes.viscosities, axes.overrides)
    )
    return tuple(rows)


def build_recipe(
    base: AlnaRecipe,
    profile_root: Path,
    scope: Scope,
    study: str,
    use_adimensionalization_tau_0: bool = DEFAULT_USE_ADIMENSIONALIZATION_TAU_0,
    uniform_use_adimensionalization_tau_0: bool | None = None,
    two_layer_use_adimensionalization_tau_0: bool | None = None,
) -> AlnaRecipe:
    """
    Retains explicit integration settings while expanding the requested physical model axes.
    """

    # A higher terminal threshold lets the existing generator cover the entire requested interval.
    degrees = (
        sorted({degree for degree in generate_degree_tab(1000) if degree <= 96} | {96})
        if scope != "test"
        else list(range(1, 9))
    )
    periods = tuple(
        float(value) for value in np.geomspace(1e-2, 1e4, 10 if scope == "test" else 40)
    )
    profiles = selected_profiles(profile_root, "PREM", "VM7")
    return replace(
        base,
        study=study,
        profiles=profiles,
        periods_years={str(degree): periods for degree in degrees},
        rheologies=build_rheologies(
            profile_root,
            scope,
            use_adimensionalization_tau_0,
            uniform_use_adimensionalization_tau_0,
            two_layer_use_adimensionalization_tau_0,
        ),
        elastic_references=(ElasticRecipe("elastic", (), profiles, base.model),),
    )


def reference_recipe(
    base: AlnaRecipe,
    profile_root: Path,
    scope: Scope,
    study: str,
    reference: str,
    use_adimensionalization_tau_0: bool = DEFAULT_USE_ADIMENSIONALIZATION_TAU_0,
    uniform_use_adimensionalization_tau_0: bool | None = None,
    two_layer_use_adimensionalization_tau_0: bool | None = None,
) -> AlnaRecipe:
    """
    Selects a sweep or independent reference rheology and its elastic control.
    """

    producer = build_recipe(
        base,
        profile_root,
        scope,
        study,
        use_adimensionalization_tau_0,
        uniform_use_adimensionalization_tau_0,
        two_layer_use_adimensionalization_tau_0,
    )
    choices = (
        producer
        if scope == "full"
        else build_recipe(
            base,
            profile_root,
            "full",
            study,
            use_adimensionalization_tau_0,
            uniform_use_adimensionalization_tau_0,
            two_layer_use_adimensionalization_tau_0,
        )
    )
    reference_packets = tuple(
        TransientPacket(
            f"reference-mantle-{str(alpha).replace(".", "p")}",
            REFERENCE_ASTHENOSPHERE_ALPHA,
            5.0,
            alpha,
            0.0,
        )
        for alpha in REFERENCE_MANTLE_ALPHAS
    )
    candidates = (
        build_rheologies(
            profile_root,
            "full",
            use_adimensionalization_tau_0,
            uniform_use_adimensionalization_tau_0,
            two_layer_use_adimensionalization_tau_0,
            reference_packets,
        )
        if reference.startswith("PREM-VM7-3e19-reference-mantle-")
        else choices.rheologies
    )
    rows = tuple(row for row in candidates if row.name == reference)

    if len(rows) != 1:

        raise ValueError("Reference rheology must select exactly one configured variation.")

    return replace(producer, rheologies=rows)
