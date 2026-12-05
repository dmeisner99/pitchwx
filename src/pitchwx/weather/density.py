"""Air density from routine surface observations (METARs).

Pitch movement from the Magnus force scales roughly in proportion to air
density, so density is the single most useful weather number for pitching.

All functions accept scalars or NumPy arrays / pandas Series.
"""

from __future__ import annotations

import numpy as np

R_DRY = 287.05  # J kg^-1 K^-1, specific gas constant for dry air
R_VAPOR = 461.5  # J kg^-1 K^-1, specific gas constant for water vapor
INHG_TO_HPA = 33.8639
FT_TO_M = 0.3048


def f_to_c(temp_f):
    """Fahrenheit to Celsius."""
    return (np.asarray(temp_f, dtype=float) - 32.0) * 5.0 / 9.0


def station_pressure_hpa(altimeter_inhg, elevation_m):
    """Convert an altimeter setting to pressure at a given elevation.

    METARs report the altimeter setting (pressure reduced to sea level using a
    standard atmosphere). This reverses that reduction for the ballpark's own
    elevation, using the National Weather Service formula.
    """
    a_hpa = np.asarray(altimeter_inhg, dtype=float) * INHG_TO_HPA
    h = np.asarray(elevation_m, dtype=float)
    return (a_hpa**0.190263 - 8.417286e-5 * h) ** (1.0 / 0.190263)


def vapor_pressure_hpa(dewpoint_c):
    """Actual vapor pressure from the dew point (Bolton 1980), in hPa."""
    td = np.asarray(dewpoint_c, dtype=float)
    return 6.112 * np.exp(17.67 * td / (td + 243.5))


def air_density(temp_c, dewpoint_c, pressure_hpa):
    """Moist air density in kg/m^3.

    rho = p_d / (R_d T) + p_v / (R_v T)

    Humid air is slightly less dense than dry air at the same temperature and
    pressure, because water vapor is lighter than the N2/O2 it displaces.
    """
    t_k = np.asarray(temp_c, dtype=float) + 273.15
    p_v = vapor_pressure_hpa(dewpoint_c) * 100.0
    p_d = np.asarray(pressure_hpa, dtype=float) * 100.0 - p_v
    return p_d / (R_DRY * t_k) + p_v / (R_VAPOR * t_k)


def density_from_metar(temp_f, dewpoint_f, altimeter_inhg, elevation_ft):
    """Air density at a ballpark from METAR-style inputs (degF, inHg, feet)."""
    p = station_pressure_hpa(altimeter_inhg, np.asarray(elevation_ft, dtype=float) * FT_TO_M)
    return air_density(f_to_c(temp_f), f_to_c(dewpoint_f), p)


# Reference density used to express "how much denser than normal" tonight is.
# 1.225 kg/m^3 is the ISA sea-level value (15 C, 1013.25 hPa, dry air).
REFERENCE_DENSITY = 1.225


def density_ratio(rho, reference: float = REFERENCE_DENSITY):
    """rho / reference. 1.05 means 5% denser air, so roughly 5% more Magnus break."""
    return np.asarray(rho, dtype=float) / reference
