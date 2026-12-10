"""
Launches every rheological hypothesis against every correctionless load assumption.
"""

from load_pipeline_cli import main

UNIFORM_USE_ADIMENSIONALIZATION_TAU_0 = False
TWO_LAYER_USE_ADIMENSIONALIZATION_TAU_0 = False

if __name__ == "__main__":

    raise SystemExit(
        main(
            uniform_use_adimensionalization_tau_0=UNIFORM_USE_ADIMENSIONALIZATION_TAU_0,
            two_layer_use_adimensionalization_tau_0=TWO_LAYER_USE_ADIMENSIONALIZATION_TAU_0,
        )
    )
