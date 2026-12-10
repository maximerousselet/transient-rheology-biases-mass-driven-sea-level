"""
Supplies synthetic numerical models for ALNA component tests.
"""

from json import dumps
from pathlib import Path

from alna.parameters import SolidEarthModelParameters, SolidEarthParameters, StructureParameters
from alna.solid_earth_model import SolidEarthModelDescription, SolidEarthNumericalModel
from alna.sub_models import SerializedProfileDescription


def make_parameters(radius_unit: float = 3.0) -> SolidEarthParameters:
    """
    Supplies explicit core boundaries without sharing caller-owned parameters.
    """

    return SolidEarthParameters(
        model=SolidEarthModelParameters(
            radius_unit=radius_unit,
            structure_parameters=StructureParameters(i_layer_icb=1, i_layer_cmb=2),
        ),
        compute_partials=False,
    )


def make_model(tmp_path: Path) -> SolidEarthNumericalModel:
    """
    Creates a solid/fluid/solid model using the production expression defaults.
    """

    description = make_profile(tmp_path, "synthetic", [0.0, 1.0, 2.0, 3.0])
    description.polynomials[r"\rho_0"] = [[3.0], [2.0], [1.0]]
    description.polynomials["v_s"][1] = [0.0]

    return description.generate_solid_earth_numerical_model(
        name="synthetic", solid_earth_parameters=make_parameters()
    )


def make_profile(path: Path, name: str, limits: list[float]) -> SolidEarthModelDescription:
    """
    Writes a dimensional elastic profile in the temporary test directory.
    """

    count = len(limits) - 1
    profile: SerializedProfileDescription = {
        "layer_names": [f"LAYER{index}" for index in range(count)],
        "r_limits": list(limits),
        "optional_crust_values": None,
        "polynomials": {
            r"\rho_0": [[3.0] for _ in range(count)],
            "v_p": [[4.0] for _ in range(count)],
            "v_s": [[2.0] for _ in range(count)],
        },
    }
    path.joinpath(f"{name}.json").write_text(dumps(profile), encoding="utf-8")

    return SolidEarthModelDescription(name=name, path=path)
