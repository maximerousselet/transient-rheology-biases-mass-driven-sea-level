import numpy as np
import pandas as pda
import pyshtools as pysh
import xarray as xr

from ..config import _Lover_number_file
from ..grid import grid180to360


def geopotential_sh2ewh_sh(data: pda.DataFrame, love_number_file: str=_Lover_number_file) -> pda.DataFrame:
    degrees = data.index.get_level_values('degree').unique().tolist()
    AE = 6371000.0 # [m]
    RHOE = 5514.0  # [kg/m^3]
    RHOW = 1000.0  # [kg/m^3]
    (_, _, klove) = np.loadtxt(love_number_file, usecols=range(1, 4), unpack=True)
        
    coef_klove_list = [[degree, order, RHOE*AE*(2*degree+1) / (3*RHOW*(1+klove[degree])) * 10**2, RHOE*AE*(2*degree+1) / (3*RHOW*(1+klove[degree])) * 10**2] for degree in degrees for order in range(0, degree+1)]
    klove_coef_pda = pda.DataFrame(coef_klove_list, columns=['degree', 'order', 'C', 'S']).set_index(['degree', 'order']).sort_index()
    return data * klove_coef_pda

def ewh_sh2ewh_grid(data: pda.DataFrame, interval:float=1, lat_max:float=89.5, lat_min:float=-89.5, lon_max:float=179.5, lon_min:float=-179.5) -> xr.DataArray:
    try:
        import lenapy.utils.harmo as lp_harmo               # TEMP : lenapy is developped by CNES and needed version >= 0.9 will shortly be available on github : https://github.com/CNES/lenapy
        
        latitudes = np.arange(lat_max, lat_min-interval, -interval)
        longitudes = np.arange(lon_min, lon_max+interval, interval)
        data_xr = lp_harmo.sh_to_grid(data.to_xarray().fillna(0).rename({'degree':'l', 'order':'m', 'C':'clm', 'S':'slm'}), unit='norm', latitude=latitudes, longitude=longitudes)
        
        data_xr = data_xr.rename({'latitude':'lat', 'longitude':'lon'}).rename('trend')
        data_xr = data_xr.sortby('lon', ascending=True).sortby('lat', ascending=False)
                
    except ImportError:
        print("lenapy is not installed. Please install it first. Uses pyshtools instead.")
        
        degrees = data.query('degree<90').index.get_level_values('degree').unique().tolist()
        data_np = data.query('degree<90').loc[:,['C', 'S']].reset_index(level=['degree', 'order']).to_numpy()
        xlm = np.zeros((2, max(degrees)+1, max(degrees)+1))
        for i in range(len(data_np)):
            xlm[0, int(data_np[i,0]), int(data_np[i,1])] = data_np[i,-2]
            xlm[1, int(data_np[i,0]), int(data_np[i,1])] = data_np[i,-1]
        
        data_xr = pysh.expand.MakeGrid2D(xlm, interval=interval, north=lat_max, south=lat_min, west=lon_min, east=lon_max)
        data_xr = xr.DataArray(data_xr, dims=['lat', 'lon'], coords={'lat':np.arange(lat_max, lat_min-interval, -interval), 'lon':np.arange(lon_min, lon_max+interval, interval)})
    
    return data_xr

def geopotential_sh2ewh_grid(data: pda.DataFrame, love_number_file: str=_Lover_number_file) -> xr.DataArray:
    return ewh_sh2ewh_grid(geopotential_sh2ewh_sh(data, love_number_file=love_number_file))

def ewh_grid2ewh_sh(data: xr.DataArray) -> pda.DataFrame:
    
    try: 
        import lenapy.utils.harmo as lp_harmo               # TEMP : lenapy is developped by CNES and needed version >= 0.9 will shortly be available on github : https://github.com/CNES/lenapy
        
        sh_pda = data.rename({"lat": "latitude", "lon": "longitude"})
        sh_pda = lp_harmo.grid_to_sh(sh_pda, lmax=89, unit="norm").to_dataframe().reset_index().rename({'l':'degree', 'm':'order', 'clm':'C', 'slm':'S'}, axis=1)
        
    except ImportError:
        print("lenapy is not installed. Please install it first. Uses pyshtools instead.")
        
        if min(data.lon) < 0:
            data = grid180to360(data)                     # pyshtools expect a longitude range of [0, 360] and a latitude range of [-90, 90]

        data_df = data.to_dataframe().sort_index().reset_index()
        d = data_df.EWH.values
        lat = data_df.lat.values
        lon = data_df.lon.values
        interval = (max(lon) - min(lon))/(len(list(set(lon)))-1)
        lmax = int(interval*90) - 1
        
        data_xr = pysh.SHCoeffs.from_least_squares(d, lat, lon, lmax=lmax).coeffs
        
        data_xr = pysh.SHGrid.from_xarray(data).expand().coeffs
        
        
        
        c_pda = xr.DataArray(data_xr[0,:,:], dims=['degree', 'order'], coords={'degree':range(data_xr[0,:,:].shape[0]), 'order':range(data_xr[0,:,:].shape[1])}).to_dataframe(name="C")
        s_pda = xr.DataArray(data_xr[1,:,:], dims=['degree', 'order'], coords={'degree':range(data_xr[1,:,:].shape[0]), 'order':range(data_xr[1,:,:].shape[1])}).to_dataframe(name="S")
        
        sh_pda = pda.concat([c_pda, s_pda], axis=1).reset_index()
        
    sh_pda = sh_pda.loc[sh_pda.degree >= sh_pda.order].set_index(['degree', 'order']).sort_index()
    
    return sh_pda

def ewh_sh2geopotential_sh(data: pda.DataFrame, love_number_file: str=_Lover_number_file) -> pda.DataFrame:
    degrees = data.index.get_level_values('degree').unique().tolist()
    AE = 6371000.0 # [m]
    RHOE = 5514.0  # [kg/m^3]
    RHOW = 1000.0  # [kg/m^3]
    (hlove, llove, klove) = np.loadtxt(love_number_file, usecols=range(1, 4), unpack=True)
        
    coef_klove_list = [[degree, order, RHOE*AE*(2*degree+1) / (3*RHOW*(1+klove[degree])) * 10**2, RHOE*AE*(2*degree+1) / (3*RHOW*(1+klove[degree])) * 10**2] for degree in degrees for order in range(0, degree+1)]
    klove_coef_pda = pda.DataFrame(coef_klove_list, columns=['degree', 'order', 'C', 'S']).set_index(['degree', 'order']).sort_index()
    return data / klove_coef_pda

def ewh_grid2geopotential_sh(data: xr.DataArray, love_number_file: str=_Lover_number_file) -> pda.DataFrame:
    return ewh_sh2geopotential_sh(ewh_grid2ewh_sh(data), love_number_file=love_number_file)