#!/usr/bin/env python3
"""
utils/physical_units.py
-----------------------
Name-based conversion of AIDA state variables to physical units, shared by the
diagnostics scripts (evaluate_aida_forecast.py, icosahedral2regular.py,
plot_forecast_leadtime_series.py). These scripts are run as
``python utils/<script>.py`` from src/, so ``utils/`` is on sys.path and this
module is imported as ``physical_units``.

Rules (decided by the variable NAME, never by data magnitude):
  - ``ln_*`` variables (ln_t, ln_p, ln_rho) are exponentiated; raw t / p / rho
    are never exponentiated.
  - Pressure: the repository convention is Pa (``ln_p`` = ln(Pa)); it is
    converted to ``pressure_unit`` ("hPa" or "Pa"), honouring a ``units``
    attribute that says hPa.
  - Specific humidity: kg/kg unless ``q_unit="g/kg"`` (x1000), honouring a
    ``units`` attribute that already says g/kg.
  - Everything else (u, v, w, T in K, rho in kg m-3) is returned unchanged.
"""

import numpy as np


def is_hpa(units) -> bool:
    """True if a units string denotes hectopascals (also inside ``ln(hPa)``)."""
    u = str(units or "").strip().lower()
    return "hpa" in u or u in ("mb", "mbar", "millibar")


def _is_g_per_kg(units) -> bool:
    u = str(units or "").strip().lower().replace(" ", "")
    return u.startswith("g/kg") or u in ("gkg-1", "gkg**-1", "g.kg-1")


def base_variable_name(var_name: str) -> str:
    """'ln_t_icosahedral' -> 't', 'q_icosahedral' -> 'q', 'ln_rho' -> 'rho'."""
    clean = var_name.replace("_icosahedral", "").lower()
    return clean[3:] if clean.startswith("ln_") else clean


def to_physical_units(
    var_name: str,
    val,
    units: str = None,
    pressure_unit: str = "hPa",
    q_unit: str = "kg/kg",
) -> np.ndarray:
    """Convert a state field to physical units based on its variable name.

    NaNs are preserved so callers can mask them.
    """
    if pressure_unit not in ("hPa", "Pa"):
        raise ValueError(f"pressure_unit must be 'hPa' or 'Pa', not {pressure_unit!r}")
    if q_unit not in ("kg/kg", "g/kg"):
        raise ValueError(f"q_unit must be 'kg/kg' or 'g/kg', not {q_unit!r}")

    clean = var_name.replace("_icosahedral", "").lower()
    val = np.asarray(val, dtype=np.float64)

    if clean.startswith("ln_"):
        val = np.exp(val)
    base = base_variable_name(var_name)

    if base == "p":
        in_hpa = is_hpa(units)
        if pressure_unit == "hPa" and not in_hpa:
            val = val / 100.0  # Pa -> hPa
        elif pressure_unit == "Pa" and in_hpa:
            val = val * 100.0  # hPa -> Pa
    elif base == "q" and q_unit == "g/kg" and not _is_g_per_kg(units):
        val = val * 1000.0  # kg/kg -> g/kg
    return val
