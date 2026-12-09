"""One observation format for every weather source.

Production runs on an instrument at the ballpark (a Kestrel or a fixed
station run by a forecaster on site). Development and backfill use airport
METARs. Both are converted to the same columns so nothing downstream cares
where the numbers came from:

    obs_time_utc          tz-aware UTC timestamp
    temp_c                air temperature
    dewpoint_c            dew point
    station_pressure_hpa  pressure at the measurement height (NOT sea-level)
    wind_from_deg         direction the wind blows from, degrees true (NaN = calm/variable)
    wind_speed_mph        sustained wind speed
    source                "metar:<station>" or "onsite:<device>"
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .density import FT_TO_M, f_to_c, station_pressure_hpa
from .wind import KNOTS_TO_MPH

STANDARD_COLUMNS = [
    "obs_time_utc", "temp_c", "dewpoint_c", "station_pressure_hpa",
    "wind_from_deg", "wind_speed_mph", "source",
]


def dewpoint_from_rh(temp_c, rh_pct):
    """Dew point from temperature and relative humidity (Magnus form)."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 1e-3, 100.0)
    gamma = np.log(rh / 100.0) + 17.67 * t / (t + 243.5)
    return 243.5 * gamma / (17.67 - gamma)


def from_metar(metars: pd.DataFrame, park_elevation_ft: float, station: str) -> pd.DataFrame:
    """Convert IEM METAR rows (see ingest/metar.py) to the standard format.

    The altimeter setting is reduced to the ballpark's elevation, not the
    airport's, because density at the field is what matters.
    """
    out = pd.DataFrame({
        "obs_time_utc": metars["valid"],
        "temp_c": f_to_c(metars["tmpf"]),
        "dewpoint_c": f_to_c(metars["dwpf"]),
        "station_pressure_hpa": station_pressure_hpa(metars["alti"],
                                                     park_elevation_ft * FT_TO_M),
        "wind_from_deg": metars["drct"].where(metars["sknt"] > 0),
        "wind_speed_mph": metars["sknt"] * KNOTS_TO_MPH,
        "source": f"metar:{station.upper()}",
    })
    return out[STANDARD_COLUMNS]


def from_onsite_csv(path: Path | str, device: str = "kestrel",
                    tz: str = "UTC") -> pd.DataFrame:
    """Load an on-site instrument log exported as CSV.

    Accepted column names (case-insensitive); provide one of each group:
      time:      time_utc | time (local, with `tz`)
      temp:      temp_c | temp_f
      moisture:  dewpoint_c | dewpoint_f | rh
      pressure:  station_pressure_hpa | station_pressure_inhg
      wind dir:  wind_from_deg (optional)
      wind spd:  wind_mph | wind_kt | wind_ms (optional)

    Kestrel meters measure station pressure directly, so no altimeter
    correction is needed. Map your export's headers to these names once and
    keep the mapping in the repo.
    """
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]

    if "time_utc" in raw:
        t = pd.to_datetime(raw["time_utc"], utc=True)
    else:
        t = pd.to_datetime(raw["time"]).dt.tz_localize(tz).dt.tz_convert("UTC")

    temp_c = raw["temp_c"] if "temp_c" in raw else f_to_c(raw["temp_f"])
    if "dewpoint_c" in raw:
        dew_c = raw["dewpoint_c"]
    elif "dewpoint_f" in raw:
        dew_c = f_to_c(raw["dewpoint_f"])
    else:
        dew_c = dewpoint_from_rh(temp_c, raw["rh"])
    if "station_pressure_hpa" in raw:
        p = raw["station_pressure_hpa"]
    else:
        p = raw["station_pressure_inhg"] * 33.8639

    if "wind_mph" in raw:
        spd = raw["wind_mph"]
    elif "wind_kt" in raw:
        spd = raw["wind_kt"] * KNOTS_TO_MPH
    elif "wind_ms" in raw:
        spd = raw["wind_ms"] * 2.23694
    else:
        spd = np.nan
    wdir = raw.get("wind_from_deg", np.nan)

    out = pd.DataFrame({
        "obs_time_utc": t, "temp_c": temp_c, "dewpoint_c": dew_c,
        "station_pressure_hpa": p, "wind_from_deg": wdir, "wind_speed_mph": spd,
        "source": f"onsite:{device}",
    })
    return out[STANDARD_COLUMNS].sort_values("obs_time_utc").reset_index(drop=True)


def prefer_onsite(onsite: pd.DataFrame | None, metar: pd.DataFrame) -> pd.DataFrame:
    """Use on-site observations where they exist and METARs outside their time span.

    METARs fill the time before the first and after the last on-site reading.
    Gaps inside the on-site record (an instrument dropout) are not filled.
    """
    if onsite is None or onsite.empty:
        return metar
    start, end = onsite["obs_time_utc"].min(), onsite["obs_time_utc"].max()
    outside = metar[(metar["obs_time_utc"] < start) | (metar["obs_time_utc"] > end)]
    return pd.concat([onsite, outside]).sort_values("obs_time_utc").reset_index(drop=True)
