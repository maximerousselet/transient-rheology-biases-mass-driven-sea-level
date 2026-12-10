import datetime
from typing import Callable

from ..utils.utils_fct import date_datetime2decimal_year

import numpy as np


def ac_as2a_phi(a0c: float, a0s: float) -> tuple[float, float]:
    phi0 = np.arctan(a0s/a0c)
    if a0c >= 0:
        if a0s <0:
            phi0 += 2*np.pi
    else:
        phi0 += np.pi
    a0 = a0c/np.cos(phi0)
    return a0, phi0

def model_poly1_n_2sins(values: np.ndarray, decimal_years: np.ndarray) -> tuple[dict, Callable]:
    if isinstance(decimal_years[0], datetime.date):
        decimal_years = date_datetime2decimal_year(decimal_years)
    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack([np.ones_like(decimal_years), decimal_years, np.sin(2*np.pi*decimal_years), -np.cos(2*np.pi*decimal_years), np.sin(4*np.pi*decimal_years), -np.cos(4*np.pi*decimal_years)])
    
    (p0, p1, a1s, a1c, a2s, a2c) = np.linalg.lstsq(A, B, rcond=None)[0][:,0]
    
    a1, phi1 = ac_as2a_phi(a1c, a1s)
    a2, phi2 = ac_as2a_phi(a2c, a2s)
    
    model = {
        "offset": p0,
        "trend": p1,
        "annual_amplitude": a1,
        "annual_phase": phi1,
        "half_annual_amplitude": a2,
        "half_annual_phase": phi2
    }
    lambda_model = lambda x: p0 + p1*x + a1*np.sin(2*np.pi*x + phi1) + a2*np.sin(4*np.pi*x + phi2)
    return model, lambda_model

def model_poly3_n_2sins(values: np.ndarray, decimal_years: np.ndarray) -> tuple[dict, Callable]:
    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack([np.ones_like(decimal_years), decimal_years, decimal_years**2, decimal_years**3, np.sin(2*np.pi*decimal_years), -np.cos(2*np.pi*decimal_years), np.sin(4*np.pi*decimal_years), -np.cos(4*np.pi*decimal_years)])
    
    (p0, p1, p2, p3, a1s, a1c, a2s, a2c) = np.linalg.lstsq(A, B, rcond=None)[0][:,0]
    
    a1, phi1 = ac_as2a_phi(a1c, a1s)
    a2, phi2 = ac_as2a_phi(a2c, a2s)
    
    model = {
        "offset": p0,
        "trend": p1,
        "quadratic": p2,
        "cubic": p3,
        "annual_amplitude": a1,
        "annual_phase": phi1,
        "half_annual_amplitude": a2,
        "half_annual_phase": phi2
    }
    lambda_model = lambda x: p0 + p1*x + p2*x**2 + p3*x**3 + a1*np.sin(2*np.pi*x + phi1) + a2*np.sin(4*np.pi*x + phi2)
    return model, lambda_model