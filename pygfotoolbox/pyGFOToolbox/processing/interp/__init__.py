from .interpolation_sin import interp_sin
from .interpolation_mssa import interp_mssa

del interpolation_mssa
del interpolation_sin

__all__ = ['interp_sin', 'interp_mssa']