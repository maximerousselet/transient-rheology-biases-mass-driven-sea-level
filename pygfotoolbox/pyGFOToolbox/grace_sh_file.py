import datetime
import logging
import os
import warnings

import numpy as np
import pandas as pda
from dateutil.relativedelta import relativedelta

from .utils import date_middle_month


class GRACESHFile:
    def __init__(self, filename: str, verbose: bool=False) -> None:
        self.in_dir: str = os.path.dirname(filename)
        self.filename: str = os.path.basename(filename)
        self.absolute_filename: str = filename
        
        self.type: str = ""
        self.mission: str = ""
        self.centre: str = ""
        self.release: str = ""
        self.period: list[datetime.date] = []
        self.middle_month_date: datetime.date = datetime.date(1, 1, 1)
        self.lmax: int = 0
        self.structure: str = ""
        self.skip_rows: int = 0
        
        self.to_ignore: bool = False
        self.to_ignore_reason: str = ""
        self.out_dir: str = ""
        
        if "JPLEM" in self.filename:
            self.centre = "JPL"
            self.structure = "grcof2"
        elif "GFZOP" in self.filename:
            self.centre = "GFZ"
            self.structure = "grcof2"
        elif "UTCSR" in self.filename:
            self.centre = "CSR"
            self.structure = "grcof2"
        elif "ITSG" in self.filename or ".gfc" in self.filename:
            self.centre = "ITSG"
            self.structure = "gfc"
                        
        if os.path.getsize(os.path.join(self.in_dir, self.filename)) == 0:
            logging.error(f"Error: File {os.path.join(self.in_dir, self.filename)} is empty ! File is skipped.")
            warnings.warn(f"Error: File {os.path.join(self.in_dir, self.filename)} is empty ! File is skipped.")
            return 

        if self.structure == "grcof2":
            params = self.filename.split("_")
            date_1, date_2 = params[1].split('-')
            date_1 = datetime.date(year=int(date_1[:4]), month=1, day=1) + relativedelta(days=int(date_1[4:])-1)
            date_2 = datetime.date(year=int(date_2[:4]), month=1, day=1) + relativedelta(days=int(date_2[4:])-1)
            self.period = [date_1, date_2]
            self.type = params[0][:3]

            match params[2]:
                case "GRAC" : self.mission = "GRACE"
                case "GRFO" : self.mission = "GRACE-FO"
            
            assert params[4][0] == "B"
            assert params[4].endswith("01")
            
            match params[4][1]:
                case "A" : self.lmax = 60
                case "B" : self.lmax = 96
                case "C" : self.lmax = 180
                case "D" : self.lmax = 30

            match params[5]:
                case "0005" : self.release = "RL05"
                case "0600" : self.release = "RL06"
                case "0601" : self.release = "RL06.1"
                case "0602" : self.release = "RL06.2"
                case "0603" : self.release = "RL06.3"
                
            with open(os.path.join(self.in_dir, self.filename), 'r') as f:
                lines = f.readlines()
                i = 0
                while not lines[i].startswith("GRCOF2"):
                    i += 1
                self.skip_rows = i

        elif self.structure == "gfc":
            params = self.filename.replace('.gfc','').split("_")
            
            date_1 = params[-1].split('-')
            date_1 = datetime.date(year=int(date_1[0]), month=int(date_1[1]), day=1)
            date_2 = date_1 + relativedelta(days=-1, months=1)
            self.period = [date_1,date_2]

            if "model" not in self.filename:
                self.type = "GSM"
            else:
                if "atmosphere_" in self.filename:
                    self.type = "GAA"
                elif "ocean_" in self.filename:
                    self.type = "GAB"
                elif "dealiasing_" in self.filename:
                    self.type = "GAC"
                elif "oceanBottomPressure_" in self.filename:
                    self.type = "GAD"
            
            if self.type == "GSM":
                self.lmax = int(params[-2][1:])

                if params[1] == "operational":
                    self.release = "Grace_operational"
                    self.mission = "GRACE-FO"
                elif "Grace" in params[0]:
                    self.release = params[0].split('-')[-1]
                    self.mission = "GRACE"
                                
                with open(os.path.join(self.in_dir, self.filename), 'r') as f:
                    lines = f.readlines()
                    i = 0
                    while not lines[i].startswith("gfc"):
                        i += 1
                    self.skip_rows = i

            elif self.type:
                
                if self.period[-1] > datetime.date(year=2018, month=1, day=1):
                    self.mission = "GRACE-FO"
                else:
                    self.mission = "GRACE"
                
                with open(os.path.join(self.in_dir, self.filename), 'r') as f:
                    lines = f.readlines()
                    
                    if "AOD1B" in lines[0]:
                        self.release = "AOD1B"
                    for i, line in enumerate(lines):
                        if "max_degree" in line:
                            self.lmax = int(line.split()[-1])
                        if line.startswith("gfc"):
                            self.skip_rows = i
                            break
        
        if len(self.period) == 2:
            self.middle_month_date = date_middle_month(self.period[0], self.period[1])
            if verbose and self.middle_month_date.day != 15:
                print(f"Warning: dataset is not centered on the month. \n {self:}")
                       
    def __str__(self) -> str:
        desc_string = ""
        desc_string += "{:->25} : {}\n".format(" File", self.filename)
        desc_string += "{:>25} : {}\n".format("Input directory", self.in_dir)
        desc_string += "{:>25} : {}\n".format("Absolute path", self.absolute_filename)
        desc_string += "\n"
        desc_string += "{:>25} : {}\n".format("Ignore file", self.to_ignore)
        desc_string += "{:>25} : {}\n".format("Ignored reason", self.to_ignore_reason)
        desc_string += "{:>25} : {}\n".format("Output directory", self.out_dir)
        desc_string += "\n"
        desc_string += "{:>25} : {}\n".format("Type", self.type)
        desc_string += "{:>25} : {}\n".format("Mission", self.mission)
        desc_string += "{:>25} : {}\n".format("Processing centre", self.centre)
        desc_string += "{:>25} : {}\n".format("Version", self.release)
        desc_string += "{:>25} : {}\n".format("Degree max", self.lmax)
        
        if len(self.period) == 2:
            str_period = "{} -> {}".format(*self.period)
        else:
            str_period = "{}".format(self.period)
            
        desc_string += "{:>25} : {}\n".format("Timespan", str_period)
        desc_string += "{:>25} : {}\n".format("Middle date", self.middle_month_date)
        desc_string += "{:>25} : {}\n".format("Structure", self.structure)
        desc_string += "{:>25} : {}\n".format("Rows to skip", self.skip_rows)
                
        return desc_string
    
    def read_data(self) -> pda.DataFrame:
        try:
            (l, m, C, S) = np.loadtxt(self.absolute_filename, skiprows=self.skip_rows, usecols=range(1, 5), dtype='i,i,d,d', unpack=True)
            data = pda.DataFrame({'date':self.middle_month_date, 'degree': l, 'order': m, 'C': C, 'S': S}).set_index(['date', 'degree', 'order']).sort_index().query('degree >= 2')
            return data
        except ValueError as e:
            logging.error(f"Error while reading file : {self.absolute_filename}. File is skipped.")
            print(self)
            print(e)
            return pda.DataFrame()
    
    def sort_dataset_outdir(self) -> None:
        if self.type == "GSM" and self.lmax != 96:
            self.to_ignore = True
            self.to_ignore_reason = "Type is GSM but lmax is not 96"
        if not self.type:
            self.to_ignore = True
            self.to_ignore_reason = "Type is not defined"
        if not self.release:
            self.to_ignore = True
            self.to_ignore_reason = "Release is not defined"
        if not self.centre: 
            self.to_ignore = True
            self.to_ignore_reason = "Centre is not defined"
        # TODO : Sorting SH files: Add more conditions to ignore files
        
        if not self.to_ignore:
            self.out_dir = os.path.join(self.type, self.release, self.centre)
                
    def is_from_same_dataset(self, other) -> bool:
        return self.type == other.type and self.centre == other.centre and self.release == other.release and self.lmax == other.lmax
