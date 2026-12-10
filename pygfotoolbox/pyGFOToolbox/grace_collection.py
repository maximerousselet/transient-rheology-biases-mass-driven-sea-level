import copy
import datetime
import pickle

import pandas as pda
import xarray as xr
from typing_extensions import Self

from .utils.utils_fct import list_date2periods_str, print_processings


class GRACECollection:
    def __init__(self) -> None:
        self.missions: list[str] = []                       # GRACE, GRACE-FO, ...
        self.type: str = ""                                 # GAA, GAC, GSM, ...
        self.centers: list[str] = []                        # CSR, JPL, GFZ, ...
        self.releases: list[str] = []                       # CSR RL06.2, JPL RL06, GFZ RL06, ...
        self.name: str = ""                                 # GRACE, GRACE-FO, ...
        self.format: str = ""                               # SH, Grid, ...
        self.unit: str = ""                                 # Stockes Coefficients, EWH [cm], ...
        self.processing: list[str | dict] = []              # for listing processing steps done : Remove mean, Remove trend, DDK5 filtered, interpolated, ...
        
        self.date: list[datetime.date] = []                 # List of dates
        self.missing_date: list[datetime.date] = []
        self.interpolated_date: list[datetime.date] = []
        self.outliers_date: xr.DataArray | xr.Dataset = xr.DataArray()      # Spatial DataArray with date, lat, lon coordinates and boolean values
        self.data: pda.DataFrame | xr.DataArray
            
    def __str__(self) -> str:
        line_format = "{:>25} : {}\n"
        desc_string = ""
        desc_string += line_format.format("Name", self.name)
        desc_string += line_format.format("Missions", ", ".join(self.missions))
        desc_string += line_format.format("Type", self.type)
        desc_string += line_format.format("Centers", ", ".join(self.centers))
        desc_string += line_format.format("Release", ", ".join(self.releases))
        desc_string += line_format.format("Format", self.format)
        desc_string += line_format.format("Unit", self.unit)
        
        desc_string += "{:>25} : {}".format("Processing steps", print_processings(self.processing)[28:])
        
        desc_string += "\n"
        period = []
        if self.date:
            period = [self.date[0].strftime("%Y-%m-%d"), self.date[-1].strftime("%Y-%m-%d")]
            if len(self.date) > 1:
                desc_string += "{:>25} : {} -> {}\n".format("Timespan", *period)
            else:
                desc_string += line_format.format("Timespan", *period)
        desc_string += line_format.format("Dates", list_date2periods_str(self.date))
        desc_string += line_format.format("Missing dates (initial)", list_date2periods_str(self.missing_date))
        desc_string += line_format.format("Interpolated dates", list_date2periods_str(self.interpolated_date))
        desc_string += "{:>25} : \n{}\n".format("Data", self.data)
        return desc_string
    
    def __repr__(self) -> str:
        return self.__str__()
    
    def __getitem__(self, key) -> Self:
        self_slice = self.copy()
        self_slice.data = self.data.loc[key]
        self_slice.update()
        return self_slice
            
    def __add__(self, other: Self) -> Self:
        assert self.format == other.format, "Format of the datasets must be the same (Grid, SH, ...)"
        assert self.unit == other.unit, "Unit of the datasets must be the same"
        
        self_copy = self.copy()
        self_copy.data = self_copy.data + other.copy().data
        self_copy.processing.append(f"Add {other.processing}")
        self_copy.name = f"{self.name} + {other.name}"
        self_copy.update()
        return self_copy
    
    def __sub__(self, other: Self) -> Self:
        assert self.format == other.format, "Format of the datasets must be the same (Grid, SH, ...)"
        assert self.unit == other.unit, "Unit of the datasets must be the same"
        
        self_copy = self.copy()
        self_copy.data = self_copy.data - other.copy().data
        self.processing.append(f"Subtract {other.processing}")
        self_copy.name = f"{self.name} - {other.name}"
        self_copy.update()
        return self_copy
    
    def update(self) -> None:
        if not self.name and len(self.centers) == 1:
            self.name += self.centers[0]
    
    def copy(self) -> Self:
        return copy.deepcopy(self)
    
    @classmethod
    def read_pickle(cls, filename: str, inplace: bool=False) -> Self:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            data.update()
        return data
           
    def to_pickle(self, filename: str) -> None:
        self.update()
        with open(filename, 'wb') as f: 
            pickle.dump(self, f)
    
    def read_csv(self):
        # TODO : Implement this function
        pass
    
    def read_tiff(self):
        # TODO : Implement this function
        pass
    
    @classmethod
    def read_xyz(cls, filename:str) -> Self:
        
        self = cls()
        
        with open(filename, 'r') as f:
            lines = f.readlines()
            i = 0
            while i < len(lines) and lines[i].startswith("#"):
                key, value = lines[i][1:].split(":")
                key = key.strip()
                value = value.strip().split(", ")
                if len(value) == 1:
                    value = value[0]
                if 'date' in key:
                    value = list(map(lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(), value))
                self.__dict__[key] = value
                i += 1
        
        return self    
    
    def to_xyz(self, filename:str, header:str="") -> None:
        
        with open(filename, 'r+') as f:
            data = f.read()
            f.seek(0)
            
            if header:
                f.write(f"# {header}\n")
            
            for key in self.__dict__.keys():
                if key not in ['data', 'date', 'outliers_date']:
                    if isinstance(self.__dict__[key], list):
                        key_value_sorted = list(sorted(self.__dict__[key]))
                        if len(self.__dict__[key]) > 0:
                            if isinstance(key_value_sorted[0], datetime.date):
                                key_value_sorted = list(map(lambda x: x.strftime("%Y-%m-%d"), key_value_sorted))
                        
                        f.write(f"# {key} : {', '.join(key_value_sorted)}\n")
                    else:
                        f.write(f"# {key} : {self.__dict__[key]}\n")
            
            f.write(data)
    
    def to_csv(self):
        # TODO : Implement this function
        pass
    
    def to_tiff(self):
        # TODO : Implement this function
        pass
    
    def to_netcdf(self, filename:str):
        # TODO : Implement this function
        pass    
    
    
    def to_sh(self):
        # TODO : Implement this function
        pass
        
    def _to_sh_ewh(self):
        # TODO : Implement this function
        pass
    
    def plot_sh(self):
        # TODO : Implement this function
        pass
    
    def plot_ts(self):
        # TODO : Implement this function
        pass
    
    def remove_trend(self):
        # TODO : Implement this function
        pass
    
    def remove_mean(self):
        # TODO : Implement this function
        pass