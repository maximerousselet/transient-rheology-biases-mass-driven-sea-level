import configparser
import datetime
import os
import time

import numpy as np
from dateutil.relativedelta import relativedelta
from pymssa import MSSA

red = "\033[1;31;40m"
green = "\033[1;32;40m"
yellow = "\033[0;33;40m"
blue = "\033[0;34;40m"
rem_color = "\033[0m"


def worker_multi_args(args):
    return args[0](*args[1])

def date_yyyymmdd2datetime(date: int | float) -> datetime.date:
    return datetime.date(int(str(date)[0:4]), int(str(date)[4:6]), int(str(date)[6:8]))

def date_decimal_year2datetime(date: float) -> datetime.date:
    year = int(date)
    left = date - year

    base = datetime.date(year, 1, 1)
    result = base + datetime.timedelta(seconds=(base.replace(year=base.year + 1) - base).total_seconds() * left)
    return result

def date_datetime2decimal_year(date: datetime.date) -> float:
    base = datetime.date(date.year, 1, 1)
    delta = date - base
    return date.year + delta.days / 365.25

def date_middle_month(date1: datetime.date, date2: datetime.date) -> datetime.date:
    delta_time = date2 - date1
    middle_month_date = date1 + relativedelta(days=(delta_time/2).days)
    if abs(middle_month_date.day - 15) <= 6:
        middle_month_date = middle_month_date.replace(day=15)
    return middle_month_date

def list_date2list_periods(list_date: list[datetime.date]) -> list[tuple[datetime.date]]:
    list_periods, period = [], []
    for date in list(sorted(list(set(list_date)))):
        if len(period) == 0:
            period.append(date)
        else:
            if abs((date - period[-1]).days - 30) <= 2:
                period.append(date)
            else:
                list_periods.append(tuple(period))
                period = [date]
    if len(period) > 0:
        list_periods.append(tuple(period))
    return list_periods

def list_periods2periods_str(list_periods: list[tuple[datetime.date]]) -> str:
    return "; ".join(f"{period[0]} -> {period[-1]}" if len(period) > 1 else f"{period[0]:}" for period in list_periods)

def list_date2periods_str(list_date: list[datetime.date]) -> str:
    return list_periods2periods_str(list_date2list_periods(list_date))
    
def ts_fill_with_nan(dates: list[datetime.date], values: list[float]) -> tuple[list[datetime.date], list[float]]:
    new_dates, new_values = [], []
    date_min, date_max = min(dates), max(dates)

    for year in range(date_min.year, date_max.year + 1):
        for month in range(1, 13):
            date = datetime.date(year, month, 15)
            if date >= date_min or date <= date_max:
                new_dates.append(date)
                if date in dates:
                    new_values.append(values[dates == date][0])
                else:
                    new_values.append(float('nan'))
    return new_dates, new_values

def _mssa_inner(data: np.ndarray, window_size: int|None, n_components: int) -> np.ndarray:
    data_mean = data.mean(axis=0)
    data_std = data.std(axis=0)
    data_centered = (data - data_mean) / data_std
    
    try:
        mssa = MSSA(window_size=window_size, n_components=n_components, verbose=False, svd_method='exact') # type: ignore
        mssa.fit(data_centered)
    except ValueError:
        mssa = MSSA(window_size=window_size, n_components=n_components, verbose=False, svd_method='randomized') # type: ignore
        mssa.fit(data_centered)
        
    return (mssa.components_.sum(axis=2).T * data_std + data_mean).T

def print_processings(processings: list | dict, depth: int=0) -> str:
    
    if isinstance(processings, str):
        return " "*28 + " |  "*depth + f" + {processings}\n"
    
    elif isinstance(processings, list):
        if len(processings) == 0:
            return " "*28
        elif len(processings) >= 1:
            desc_string = ""
            for process_step in processings:
                desc_string += print_processings(process_step, depth)
            return desc_string
        
    elif isinstance(processings, dict):
        desc_string = ""
        for key in processings.keys():
            desc_string += " "*28 + " |  "*(depth-1) + key + "\n"
            desc_string += print_processings(processings[key], depth+1)
        return desc_string

    return ""

def read_solutions_ini(filename: str) -> dict:
    solutions = configparser.ConfigParser()
    solutions.read(filename)
    return {section:dict(solutions[section]) for section in solutions.sections()}

def get_window_size() -> tuple[int, int]:
    try:
        win_columns, win_rows = os.get_terminal_size()
    except:
        win_columns, win_rows = 90, 30
    win_rows = int(win_rows)
    win_columns = int(win_columns)
    return win_columns, win_rows

def print_start(name:str) -> list[float]:
    win_columns, _ = get_window_size()
    
    title = "-"*win_columns + "\n"
    
    name = red+name.upper()+rem_color
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    remaining_width =  win_columns - len(time_str) - 21 + len(red) + len(rem_color)
    title += f"##########{name:^{remaining_width}}{time_str} ##########\n"
    
    title += "-"*win_columns + "\n"
    
    print(title)
    
    return [time.time()]

def print_end(time_list:list[float]) -> None:
    win_columns, _ = get_window_size()
    
    time_list.append(time.time())
    
    
    elapsed_time_str = "step: " + yellow + elapsed2str(time_list[-1] - time_list[-2]) + rem_color
    remaining_width = win_columns + len(yellow) + len(rem_color)
    title = f"{elapsed_time_str:>{remaining_width}}"
    
    title += "-"*win_columns + "\n"
    
    name = red+"END"+rem_color
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_total_str = "elapsed: " + yellow + elapsed2str(time_list[-1] - time_list[0], large=True) + rem_color  
    remaining_width =  win_columns - len(time_str) - len(elapsed_total_str) - 23 + len(red) + len(yellow) + 2*len(rem_color)
    title += f"##########{name:^{remaining_width}}{time_str}, {elapsed_total_str} ##########\n"
    
    title += "-"*win_columns + "\n"
    print(title)
    

def print_step(name:str, time_list:list[float]) -> None:
    win_columns, _ = get_window_size()
    
    time_list.append(time.time())
    
    elapsed_time_str = "step: " + yellow + elapsed2str(time_list[-1] - time_list[-2]) + rem_color
    remaining_width = win_columns + len(yellow) + len(rem_color)
    title = f"{elapsed_time_str:>{remaining_width}}"
    
    name = green+name+rem_color
    time_str = datetime.datetime.now().strftime('%H:%M:%S')
    elapsed_time_start_str = yellow + elapsed2str(time_list[-1] - time_list[0], large=True) + rem_color
    remaining_width =  win_columns - len(time_str) - len(elapsed_time_start_str) - 22 + len(green) + 2*len(rem_color) + len(yellow)
    title += f"\n##########{name:^{remaining_width}}{time_str} {elapsed_time_start_str} ##########\n"
    
    print(title)

def elapsed2str(elapsed_time: float, large: bool=False) -> str:
    s = elapsed_time%60
    
    m = (elapsed_time-s)//60
    
    h = m//60
    m = int(m%60)
    
    d = int(h//24)
    h = int(h%24)
    
    time_str = ""
    if d > 0:
        time_str += f"{d:02d}day" + ("s " if d > 1 else " ")
    if h > 0 or large:
        time_str += f"{h:02d}h"
    if m > 0 or large:
        time_str += f"{m:02d}'"
    time_str += f'{s:02.0f}"'
    return time_str