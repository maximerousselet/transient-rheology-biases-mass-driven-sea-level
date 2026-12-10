
import xarray as xr

def grid360to180(data_xr: xr.DataArray) -> xr.DataArray:
    """
    Convert a 360-degree longitude grid to a 180-degree longitude grid.
    """
    
    idx_0_180 = (data_xr.lon<=180)
    data_0_180 = data_xr[:,idx_0_180].rename("EWH")
    
    idx__180_0 = (data_xr.lon>=180)&(data_xr.lon<360)
    data__180_0 = data_xr[:,idx__180_0].assign_coords(lon=(data_xr[:,idx__180_0].lon - 360)).rename("EWH")
                
    data_xr = xr.merge([data__180_0, data_0_180], join="outer", compat="no_conflicts").EWH
        
    return data_xr

def grid180to360(data_xr: xr.DataArray) -> xr.DataArray:
    """
    Convert a 180-degree longitude grid to a 360-degree longitude grid.
    """
    
    idx_180_360 = (data_xr.lon<=0)
    idx_180_360 = data_xr[:,idx_180_360].assign_coords(lon=(data_xr[:,idx_180_360].lon + 360)).rename("EWH")
    
    idx_0_180 = (data_xr.lon>=0)
    data_0_180 = data_xr[:,idx_0_180].rename("EWH")
                
    data_xr = xr.merge([data_0_180, idx_180_360], join="outer", compat="no_conflicts").EWH
        
    return data_xr