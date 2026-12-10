from __future__ import annotations

from typing import overload

import numpy as np

# MSSA restart: optional persistent cell checkpoints.
from ..mssa_checkpoint import checkpoint_cells

from ...utils import _mssa_inner
from ... import GRACECollectionGrid

@overload
def apply_mssa_filter(grace_collection_grid:GRACECollectionGrid, window_size:int|None, n_components:int, n_neigh:int, dist_neigh:int) -> GRACECollectionGrid: ...
@overload
def apply_mssa_filter(grace_collection_grid: list[GRACECollectionGrid], window_size:int|None, n_components:int, n_neigh:int, dist_neigh:int) -> list[GRACECollectionGrid]: ...
def apply_mssa_filter(grace_collection_grid: GRACECollectionGrid|list[GRACECollectionGrid], window_size: int|None, n_components: int, n_neigh: int, dist_neigh: int) -> GRACECollectionGrid|list[GRACECollectionGrid]:
    
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return apply_mssa_filter([grace_collection_grid], window_size=window_size, n_components=n_components, n_neigh=n_neigh, dist_neigh=dist_neigh)[0]
    
    elif isinstance(grace_collection_grid, list):
        
        n_dataset = len(grace_collection_grid)
        
        date_min = max([grace_collection.data.date.min() for grace_collection in grace_collection_grid])
        date_max = min([grace_collection.data.date.max() for grace_collection in grace_collection_grid])
        grace_collection_grid_list_mssa_filter = [grace_collection.copy()[date_min:date_max] for grace_collection in grace_collection_grid]
                    
        n_lat = grace_collection_grid_list_mssa_filter[0].data.lat.size
        n_lon = grace_collection_grid_list_mssa_filter[0].data.lon.size
        # MSSA restart: input neighbours remain unchanged; only output cells are restored.
        for (i, j) in checkpoint_cells("filter", [(i, j) for i in range(n_lat) for j in range(n_lon)], grace_collection_grid_list_mssa_filter, None, "Spatio-temporal filter using M-SSA"):
            
            data = []
            for j_neigh in range(-n_neigh, n_neigh+1):
                j_p = (j + j_neigh * dist_neigh) % n_lon
                for k in range(n_dataset):
                    data.append(grace_collection_grid[k].data[:,i,j_p].values)
            data = np.vstack(data).T
            
            rcs_sum = _mssa_inner(data, window_size, n_components)
                        
            for k in range(n_dataset):
                grace_collection_grid_list_mssa_filter[k].data[:,i,j] = rcs_sum[n_dataset*n_neigh + k,:]
                    
        for grace_collection in grace_collection_grid_list_mssa_filter:
            grace_collection.processing.append(f'MSSA Filter (M={window_size} NComp={n_components})')
            grace_collection.update()
                
        return grace_collection_grid_list_mssa_filter
    