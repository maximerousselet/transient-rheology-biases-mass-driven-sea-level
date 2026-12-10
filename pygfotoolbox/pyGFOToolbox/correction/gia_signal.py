import datetime
import os
from typing import overload
from urllib.error import URLError

import numpy as np
import xarray as xr

from .. import GRACECollectionGrid
from ..config import input_cache_dir as cache_dir
from ..grid import grid360to180
from ..utils import (date_datetime2decimal_year, download_data,
                     read_solutions_ini)

here_dir = os.path.dirname(os.path.abspath(__file__))
gia_correction_url_file = os.path.join(here_dir, "GIA_corrections.ini")

@overload
def correct_for_gia(grace_collection_grid: GRACECollectionGrid, gia_model:str=..., verbose:bool=...) -> GRACECollectionGrid: ...
@overload 
def correct_for_gia(grace_collection_grid: list[GRACECollectionGrid], gia_model:str=..., verbose:bool=...) -> list[GRACECollectionGrid]: ...
def correct_for_gia(grace_collection_grid: GRACECollectionGrid|list[GRACECollectionGrid], gia_model: str="PELTIER", verbose: bool=True) -> GRACECollectionGrid|list[GRACECollectionGrid]:
        
    if isinstance(grace_collection_grid, list):
        return [correct_for_gia(grace_collection, gia_model=gia_model, verbose=verbose) for grace_collection in grace_collection_grid]
    
    else:
        grace_collection_grid_corr = grace_collection_grid.copy()
        
        gia_corrections = read_solutions_ini(gia_correction_url_file)
        
        gia_files = list(filter(lambda x: "Tellus_GIA_L3" in x and "nc" in x, os.listdir(cache_dir)))
        
        if not gia_files:
            raise FileNotFoundError("Missing pinned workspace GIA models. Restore source inputs.")
        gia_corrections_dict = {}
        gia_files = list(filter(lambda x: "Tellus_GIA_L3" in x and "nc" in x, os.listdir(cache_dir)))
        for gia_file in gia_files:
            gia_author = gia_file.split('_')[3]
            if "CARON" in gia_author: gia_author = "CARON"
            elif "PELTIER" in gia_author: gia_author = "PELTIER"
            elif "WAHR" in gia_author: gia_author = "WAHR"
            
            gia_size = 0
            if "1-DEG" in gia_file: gia_size = 1
            elif "0.5-DEG" in gia_file: gia_size = 0.5
            
            if gia_size != 0:
                gia_corrections_dict[f"{gia_author}"] = os.path.join(cache_dir, gia_file)
        
        if gia_model not in gia_corrections_dict:
            raise FileNotFoundError(f"Requested GIA model {gia_model} is not cached.")
        
        gia_id = "_".join(os.path.basename(gia_corrections_dict[gia_model]).replace('.nc','').split("_")[3:-1])
        
        gia_data_xr = read_gia_model(gia_corrections_dict[gia_model])
        
        same_lon = np.array_equal(gia_data_xr.lon.values, grace_collection_grid_corr.data.lon.values)
        same_lat = np.array_equal(gia_data_xr.lat.values, grace_collection_grid_corr.data.lat.values)
        if not (same_lon and same_lat):
            gia_data_xr = gia_data_xr.interp(
                lon=grace_collection_grid_corr.data.lon,
                lat=grace_collection_grid_corr.data.lat,
                method="cubic",
                kwargs={"fill_value": None, "bounds_error": False},
            )
            
        gia_data_spread_xr = spread_gia_signal_over_time(gia_data_xr, grace_collection_grid_corr.data.date.values)
        
        grace_collection_grid_corr.data = grace_collection_grid_corr.data - gia_data_spread_xr
        grace_collection_grid_corr.processing.append(f"Corrected for GIA ({gia_id})")
        return grace_collection_grid_corr
                
def read_gia_model(filename: str) -> xr.DataArray:
    
    gia_grid = xr.open_dataset(filename)
    
    gia_regridded = grid360to180(gia_grid.GIA_mass_rate_300km_smooth * 100)
    
    return gia_regridded

def spread_gia_signal_over_time(gia_grid: xr.DataArray, dates: list[datetime.datetime]) -> xr.DataArray:
    gia_grid_spread = []
    for date in dates:
        g_date = date_datetime2decimal_year(date)
        gia_grid_spread.append(g_date * gia_grid)
        
    gia_grid_spread = xr.DataArray(gia_grid_spread, dims=['date','lat','lon'], coords={'date':dates, 'lat':gia_grid.lat, 'lon':gia_grid.lon})
    
    return gia_grid_spread - gia_grid_spread.mean(dim='date')
