"""
Prepares the approved anchored C01 continuation and conventional IERS solid-Earth pole tide.
"""

import numpy as np
import xarray as xr

IERS_POLE_MODEL = "IERS 2018 secular pole; conventional k2=0.3077+0.0036i"
CENTRIFUGAL_SCALE = (2 * np.pi / 86164.0) ** 2 * 6371000.0**3 / (np.sqrt(15) * 3.986004418e14)

__all__ = ["extend_c01", "conventional_pole_tide", "IERS_POLE_MODEL", "CENTRIFUGAL_SCALE"]


def extend_c01(pole: xr.Dataset, end_year: float = 2023.0) -> xr.Dataset:
    """
    Continues x/y with 2003–2020 OLS slopes anchored at the last observed coordinates.
    """

    epochs = np.asarray(pole.pole_epoch.values, dtype=float)

    if (
        epochs.size < 2
        or not np.isfinite(epochs).all()
        or np.any(np.diff(epochs) <= 0)
        or not np.isfinite(end_year)
    ):

        raise ValueError("C01 continuation requires finite increasing epochs and endpoint.")

    if epochs[-1] >= end_year:

        return pole.copy(deep=True)

    selected = (epochs >= 2003) & (epochs <= 2020)

    if selected.sum() < 2 or epochs[selected][-1] < 2020:

        raise ValueError("C01 continuation requires observed coverage of the 2003–2020 fit.")

    spacing = float(np.median(np.diff(epochs)))
    appended = np.arange(1, int(np.ceil((end_year - epochs[-1]) / spacing)) + 1) * spacing
    appended[-1] = end_year - epochs[-1]
    result = pole.reindex(pole_epoch=np.r_[epochs, epochs[-1] + appended])
    result["pole_extrapolated"] = (
        "pole_epoch",
        np.arange(result.sizes["pole_epoch"]) >= epochs.size,
    )

    for name in ("pole_x_arcsec", "pole_y_arcsec"):

        source = pole[name]

        if source.attrs.get("units") != "arcsec" or not np.isfinite(source.values).all():

            raise ValueError("C01 continuation requires finite x/y in declared arcseconds.")

        slope = float(np.polyfit(epochs[selected] - 2003, source.values[selected], 1)[0])
        result[name].values[epochs.size :] = float(source[-1]) + slope * appended
        result.attrs[f"{name}_continuation_slope_arcsec_per_year"] = slope

    result.attrs.update(
        {
            "pole_continuation": "2003–2020 OLS x/y slopes, anchored at final observed value",
            "pole_last_observed_year": float(epochs[-1]),
            "pole_extended_through_year": end_year,
            "pole_extrapolated_errors": "not estimated; source errors retained, new errors NaN",
        }
    )
    return result


def conventional_pole_tide(pole: xr.Dataset, provenance: str) -> xr.Dataset:
    """
    Computes IERS C21/S21 Stokes contributions from signed radian anomalies, retaining metadata.
    """

    if not provenance.strip() or "unknown" in provenance.lower():

        raise ValueError("Conventional correction requires a declared input convention.")

    for name in ("m1", "m2"):

        if pole[name].dims != ("time",) or pole[name].attrs.get("units") != "rad":

            raise ValueError("Conventional pole tide requires time-labelled signed radians.")

    if pole.attrs.get("signs") != "m1=x-xs; m2=-(y-ys)":

        raise ValueError("Conventional pole tide requires the IERS anomaly signs.")

    result = pole.copy(deep=True)
    # IERS chapter 6.4: real/imaginary k2 multiply the two spatial quadratures.
    result["conventional_c21"] = -CENTRIFUGAL_SCALE * (0.3077 * pole.m1 + 0.0036 * pole.m2)
    result["conventional_s21"] = -CENTRIFUGAL_SCALE * (0.3077 * pole.m2 - 0.0036 * pole.m1)

    for name in ("conventional_c21", "conventional_s21"):

        result[name].attrs = {"units": "1"}

    result.attrs.update(
        {
            "correction_provenance": provenance,
            "correction_action": "removed_from_input",
            "conventional_pole_model": IERS_POLE_MODEL,
            "centrifugal_stokes_per_radian": CENTRIFUGAL_SCALE,
            "pole_tide_equations": "IERS Conventions chapter 6.4; exact k2 and ALNA constants",
        }
    )
    return result
