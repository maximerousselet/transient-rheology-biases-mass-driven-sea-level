from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

from ..utils import ts_fill_with_nan

if TYPE_CHECKING:
    from .. import GRACECollectionGrid, GRACECollectionSH

def plot_sh_time_series(*grace_collection_sh_list: GRACECollectionSH, coef: str, degree: int, order: int, show: bool=False, filename: str|None=None, ax: plt.Axes|None=None) -> None:
    
    if len(grace_collection_sh_list) == 1 and isinstance(grace_collection_sh_list[0], list):
        return plot_sh_time_series(*grace_collection_sh_list[0], coef=coef, degree=degree, order=order, show=show, filename=filename, ax=ax)
    
    else:
        if ax is None:
            _, ax = plt.subplots()
        dates = []
        for grace_collection_sh in grace_collection_sh_list:
            dates_t = grace_collection_sh.data.index.get_level_values('date').unique().to_list()
            values_t = grace_collection_sh.data.loc[:,degree,order].values
            
            dates += list(dates_t)
            
            new_dates, new_values = ts_fill_with_nan(dates_t, values_t)
            ax.plot(new_dates, new_values, label=grace_collection_sh.name)
            
        dates = list(sorted(list(set(dates))))
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylabel(grace_collection_sh_list[0].unit)
        ax.set_xlabel("Date")
        ax.set_title(f"Time series {degree} {order}")
        ax.legend()
        if show:
            plt.show()
        if filename is not None:
            plt.savefig(filename, dpi=300)

def plot_grid_time_series(*grace_collection_grid_list: GRACECollectionGrid, lon: int, lat: int, show: bool=False, filename: str|None=None, ax: plt.Axes|None=None) -> None:
    
    if len(grace_collection_grid_list) == 1 and isinstance(grace_collection_grid_list[0], list):
        return plot_grid_time_series(*grace_collection_grid_list[0], lon=lon, lat=lat, show=show, filename=filename, ax=ax)
    
    else:
        if ax is None:
            _, ax = plt.subplots()
        dates = []
        for grace_collection_grid in grace_collection_grid_list:
            dates_t = grace_collection_grid.data.date.values
            values_t = grace_collection_grid.data.sel(lon=lon, lat=lat, method='nearest').values
            
            dates += list(dates_t)
            
            new_dates, new_values = ts_fill_with_nan(dates_t, values_t)
            ax.plot(new_dates, new_values, label=grace_collection_grid.name)
        
        dates = list(sorted(list(set(dates))))
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylabel(grace_collection_grid.unit)
        ax.set_xlabel("Date")
        ax.set_title(f"Time series {lon}°E {lat}°N")
        ax.legend()
        if show:
            plt.show()
        if filename is not None:
            plt.savefig(filename, dpi=300)
        
        