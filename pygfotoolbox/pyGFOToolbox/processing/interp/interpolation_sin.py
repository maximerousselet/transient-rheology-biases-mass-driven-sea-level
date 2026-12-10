import datetime
import os
from multiprocessing import Pool as Pool_multi
from typing import overload

import numpy as np
import xarray as xr
from tqdm.autonotebook import tqdm

from pyGFOToolbox.utils.utils_fct import worker_multi_args

from ... import GRACECollectionGrid
from ...analysis import model_poly3_n_2sins
from ...utils import date_datetime2decimal_year


@overload
def interp_sin(grace_collection_grid: GRACECollectionGrid, tqdm_pos:int) -> GRACECollectionGrid: ...
@overload
def interp_sin(grace_collection_grid: list[GRACECollectionGrid], tqdm_pos:int) -> list[GRACECollectionGrid]: ...
def interp_sin(grace_collection_grid: GRACECollectionGrid|list[GRACECollectionGrid], tqdm_pos:int=0) -> GRACECollectionGrid|list[GRACECollectionGrid]:
        
    if isinstance(grace_collection_grid, list):
        queue = []
        for i, grace_collection in enumerate(grace_collection_grid):
            queue.append([interp_sin, (grace_collection, tqdm_pos+i)])
        with Pool_multi(os.cpu_count()) as pool:
            results = list(pool.imap_unordered(worker_multi_args, queue))
        return results
    
    else:
        grace_collection_grid_interpolated = grace_collection_grid.copy()
        
        date_provided_datetime = grace_collection_grid.data.date.values
        date_provided_decimal_year = np.vectorize(date_datetime2decimal_year)(date_provided_datetime)
        date_min, date_max = min(date_provided_datetime), max(date_provided_datetime)
        
        date_full_datetime = []
        for year in range(date_min.year, date_max.year+1):
            for month in range(1, 13):
                date = datetime.date(year, month, 15)               # Suppose that all the date are centered in the 15 of the month
                if date >= date_min and date <= date_max:
                    date_full_datetime.append(date)
                    
        date_full_datetime = np.array(date_full_datetime)
        date_full_decimal_year = np.vectorize(date_datetime2decimal_year)(date_full_datetime)
        
        date_missing_datetime = np.setdiff1d(date_full_datetime, date_provided_datetime)
        date_missing_decimal_year = np.vectorize(date_datetime2decimal_year)(date_missing_datetime)
                
        date_list = list(date_missing_datetime)
        lat_list = list(grace_collection_grid_interpolated.data.lat.values)
        lon_list = list(grace_collection_grid_interpolated.data.lon.values)

        to_interpolate_xr = xr.DataArray(np.full((len(date_list), len(lat_list), len(lon_list)), np.nan), dims=['date', 'lat', 'lon'], coords={'date': date_list, 'lat': lat_list, 'lon': lon_list}, name="EWH")
        grace_collection_grid_interpolated.data = xr.merge([grace_collection_grid_interpolated.data.rename('EWH'), to_interpolate_xr]).sortby(['date', 'lon'], ascending=True).sortby('lat', ascending=False).EWH
                
        # provided_index = np.array([date in date_provided_decimal_year for date in date_full_decimal_year])
        missing_index = np.array([date in date_missing_decimal_year for date in date_full_decimal_year])
        
        for (i, j) in tqdm([(i, j) for i in range(grace_collection_grid.data.lat.size) for j in range(grace_collection_grid.data.lon.size)], smoothing=0, desc=f"Interpolating (Poly 3 + 2 Sin) : {', '.join(grace_collection_grid_interpolated.centers)}", position=tqdm_pos):
                
            _, model = model_poly3_n_2sins(grace_collection_grid.data[:,i,j].values, date_provided_decimal_year)
            grace_collection_grid_interpolated.data[:,i,j][missing_index] = model(date_missing_decimal_year)
                
        grace_collection_grid_interpolated.data = grace_collection_grid_interpolated.data.astype(float)
        grace_collection_grid_interpolated.interpolated_date = list(date_missing_datetime)
        grace_collection_grid_interpolated.processing.append("Interpolated missing data (Poly 3 + 2 Sin)")
        grace_collection_grid_interpolated.update()
        
        return grace_collection_grid_interpolated
            