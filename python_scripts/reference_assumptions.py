"""
Shares the user-confirmed reference choices between the single-model and sweep launchers.
"""

from alna.load_study_design import REFERENCE_MANTLE_ALPHAS
from load_models.pipeline_design import ReferenceLoad

# Alpha defaults are maintained by update_study_alphas.py; Delta=5 and tau_h=100,000 years.
REFERENCE_RHEOLOGIES = {
    f"{alpha:.2f}": f"PREM-VM7-3e19-reference-mantle-{str(alpha).replace(".", "p")}"
    for alpha in REFERENCE_MANTLE_ALPHAS
}
REFERENCE_MANTLE_ALPHA = next(iter(REFERENCE_RHEOLOGIES))
REFERENCE_RHEOLOGY = REFERENCE_RHEOLOGIES[REFERENCE_MANTLE_ALPHA]
REFERENCE_LOAD = ReferenceLoad("filled_mssa", "trend", "mean", False)

__all__ = ["REFERENCE_RHEOLOGIES", "REFERENCE_MANTLE_ALPHA", "REFERENCE_RHEOLOGY", "REFERENCE_LOAD"]
