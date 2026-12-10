from __future__ import annotations

from copy import deepcopy

# MSSA restart: optional persistent stage and cell checkpoints.
from ..mssa_checkpoint import checkpoint_cells, checkpoint_stage
from typing import overload

import numpy as np
import xarray as xr

from ...processing.interp import interp_sin
from ...utils import _mssa_inner
from ... import GRACECollectionGrid

@overload
def interp_mssa(grace_collection_grid: list[GRACECollectionGrid], window_size:int|None, n_components:int, n_sigma:int|None) -> tuple[list[GRACECollectionGrid],list[GRACECollectionGrid],list[GRACECollectionGrid]]: ...
@overload
def interp_mssa(grace_collection_grid: GRACECollectionGrid, window_size:int|None, n_components:int, n_sigma:int|None) -> tuple[GRACECollectionGrid]: ...
def interp_mssa(grace_collection_grid: list[GRACECollectionGrid]|GRACECollectionGrid, window_size:int|None, n_components:int, n_sigma:int|None=3) -> tuple[list[GRACECollectionGrid],list[GRACECollectionGrid],list[GRACECollectionGrid]]|tuple[GRACECollectionGrid]:
    
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return (step[0] for step in interp_mssa([grace_collection_grid], window_size=window_size, n_components=n_components, n_sigma=n_sigma)) # type: ignore
    
    elif isinstance(grace_collection_grid, list):

        grace_collection_grid_interpolated_sin = checkpoint_stage("sin", lambda: interp_sin(grace_collection_grid))
        
        if n_sigma is not None:              
            grace_collection_grid_filtered_sigma = _sigma_mssa_filter_inner(grace_collection_grid_interpolated_sin, window_size=window_size, n_components=n_components, n_sigma=n_sigma)
        else:
            grace_collection_grid_filtered_sigma = deepcopy(grace_collection_grid_interpolated_sin)
        
        grace_collection_grid_interpolated_mssa = _interp_mssa_inner(grace_collection_grid_filtered_sigma, window_size=window_size, n_components=n_components)
        
        return (grace_collection_grid_interpolated_sin, grace_collection_grid_filtered_sigma, grace_collection_grid_interpolated_mssa)

@overload
def _sigma_mssa_filter_inner(grace_collection_grid:list[GRACECollectionGrid], window_size:int|None, n_components:int, n_sigma:int) -> list[GRACECollectionGrid]: ...
@overload
def _sigma_mssa_filter_inner(grace_collection_grid:GRACECollectionGrid, window_size:int|None, n_components:int, n_sigma:int) -> GRACECollectionGrid: ...
def _sigma_mssa_filter_inner(grace_collection_grid:list[GRACECollectionGrid]|GRACECollectionGrid, window_size: int|None, n_components: int, n_sigma: int=3) -> list[GRACECollectionGrid]|GRACECollectionGrid:
    
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return _sigma_mssa_filter_inner([grace_collection_grid], window_size=window_size, n_components=n_components, n_sigma=n_sigma)[0]

    elif isinstance(grace_collection_grid, list):
    
        date_min = max([grace_collection.data.date.min() for grace_collection in grace_collection_grid])
        date_max = min([grace_collection.data.date.max() for grace_collection in grace_collection_grid])
        grace_collection_grid_list_filtered = [grace_collection.copy()[date_min:date_max] for grace_collection in grace_collection_grid]

        outliers_date = np.full((len(grace_collection_grid_list_filtered), *grace_collection_grid_list_filtered[0].data.shape), False)
        
        # MSSA restart: restore arrays and resume after the last saved cell.
        cells = [(i, j) for i in range(grace_collection_grid_list_filtered[0].data.lat.size) for j in range(grace_collection_grid_list_filtered[0].data.lon.size)]
        for (i, j) in checkpoint_cells("outliers", cells, grace_collection_grid_list_filtered, outliers_date, f"Filtering outliers using M-SSA (sigma={n_sigma})"):

            data = np.vstack([grace_collection.data[:,i,j].values for grace_collection in grace_collection_grid_list_filtered]).T
            
            rcs_sum = _mssa_inner(data, window_size, n_components)
                    
            ts_mean_recon = rcs_sum.mean(axis=0)
            
            sigma = np.std(ts_mean_recon)
            ts_mean_recon_max = ts_mean_recon+n_sigma*sigma
            ts_mean_recon_min = ts_mean_recon-n_sigma*sigma
            
            for k in range(len(grace_collection_grid_list_filtered)):
                outliers_date[k,:,i,j] = (data[:,k] < ts_mean_recon_min) | (data[:,k] > ts_mean_recon_max)
                grace_collection_grid_list_filtered[k].data[:,i,j][outliers_date[k,:,i,j]] = ts_mean_recon[outliers_date[k,:,i,j]]
                    
        for k in range(len(grace_collection_grid_list_filtered)):
            grace_collection_grid_list_filtered[k].outliers_date = xr.DataArray(outliers_date[k], dims=['date', 'lat', 'lon'], coords={'date':grace_collection_grid_list_filtered[k].data.date, 'lat':grace_collection_grid_list_filtered[k].data.lat, 'lon':grace_collection_grid_list_filtered[k].data.lon.values}).rename("_".join([grace_collection_grid_list_filtered[k].type, grace_collection_grid_list_filtered[k].name]))
            grace_collection_grid_list_filtered[k].processing.append(f"Outliers filtered using M-SSA (sigma={n_sigma})")
            grace_collection_grid_list_filtered[k].update()
            
        return grace_collection_grid_list_filtered

@overload
def _interp_mssa_inner(grace_collection_grid: list[GRACECollectionGrid], window_size: int|None, n_components: int) -> list[GRACECollectionGrid]: ...
@overload
def _interp_mssa_inner(grace_collection_grid: GRACECollectionGrid, window_size: int|None, n_components: int) -> GRACECollectionGrid: ...
def _interp_mssa_inner(grace_collection_grid: list[GRACECollectionGrid]|GRACECollectionGrid, window_size: int|None, n_components: int) -> list[GRACECollectionGrid]|GRACECollectionGrid:
    
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return _interp_mssa_inner([grace_collection_grid], window_size=window_size, n_components=n_components)[0]
    
    elif isinstance(grace_collection_grid, list):
        date_min = max([grace_collection.data.date.min() for grace_collection in grace_collection_grid])
        date_max = min([grace_collection.data.date.max() for grace_collection in grace_collection_grid])
        grace_collection_grid_interpolated_mssa = [grace_collection.copy()[date_min:date_max] for grace_collection in grace_collection_grid]

        missing_date_index_per_dataset = []
        for grace_collection in grace_collection_grid_interpolated_mssa:
            missing_date_index_per_dataset.append([date in grace_collection.interpolated_date for date in grace_collection.data.date.values])

        missing_date_index_per_dataset = np.array(missing_date_index_per_dataset)
        
        index_coord_list = [(i, j) for i in range(grace_collection_grid_interpolated_mssa[0].data.lat.size) for j in range(grace_collection_grid_interpolated_mssa[0].data.lon.size)]
        # MSSA restart: save completed interpolation cells periodically.
        for (i, j) in checkpoint_cells("interpolation", index_coord_list, grace_collection_grid_interpolated_mssa, None, "Interpolating missing data with M-SSA"):
            data = np.vstack([grace_collection.data[:,i,j].values for grace_collection in grace_collection_grid_interpolated_mssa]).T
            
            deviation_prev = 100
            deviation = 99
            numit = 0
            while (deviation >= 0.1) and (numit < 100) and (abs((deviation_prev-deviation)/deviation_prev) > 5e-4):
                numit += 1
                data_previous = deepcopy(data)
                deviation_prev = deviation
                
                rcs_sum = _mssa_inner(data, window_size, n_components)
                
                data.T[missing_date_index_per_dataset] = rcs_sum[missing_date_index_per_dataset]
                
                changed_data = data.T[missing_date_index_per_dataset]
                changed_data_previous = data_previous.T[missing_date_index_per_dataset]
                                
                norm = np.std(changed_data_previous)*np.std(changed_data)
                norm = norm if norm != 0 else 1
                deviation = np.sqrt(sum((changed_data_previous - changed_data)**2)/(norm))
                            
            for k in range(data.shape[1]):
                grace_collection_grid_interpolated_mssa[k].data[:,i,j] = data[:,k]
                            
        for grace_collection in grace_collection_grid_interpolated_mssa:
            grace_collection.processing.append(f"Interpolated using M-SSA (M={window_size} NComp={n_components})")
            grace_collection.update()
        
        return grace_collection_grid_interpolated_mssa


