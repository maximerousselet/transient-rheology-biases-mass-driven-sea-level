from .conversion import geopotential_sh2ewh_grid, geopotential_sh2ewh_sh, ewh_sh2ewh_grid, ewh_sh2geopotential_sh, ewh_grid2ewh_sh, ewh_grid2geopotential_sh

del conversion

__all__ = ['geopotential_sh2ewh_grid', 'geopotential_sh2ewh_sh', 'ewh_sh2ewh_grid', 'ewh_sh2geopotential_sh', 'ewh_grid2ewh_sh', 'ewh_grid2geopotential_sh']