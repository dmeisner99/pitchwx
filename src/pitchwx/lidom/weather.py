"""Live METARs (aviationweather.gov) and per-park air density for LIDOM.

Live METARs come from the Aviation Weather Center. NOAA data is public, but
aviationweather.gov does not send CORS headers, so the browser dashboard gets
its weather from a workflow-published JSON file rather than direct fetches.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import requests

from pitchwx.weather.density import INHG_TO_HPA, density_from_metar

from .config import require_park_field

AVIATION_WEATHER_URL = "https://aviationweather.gov/api/data/metar"
USER_AGENT = "pitchwx/0.1 (+https://github.com/dmeisner99/pitchwx; LIDOM research)"
HPA_PER_INHG = 33.8639
KNOTS_TO_MPH = 1.15078
NEAREST_REPORT_MINUTES = 90


def hpa_to_inhg(altimeter_hpa: Any) -> Any:
    """Convert hPa to inches of mercury (altimeter setting)."""
    return np.asarray(altimeter_hpa, dtype=float) / HPA_PER_INHG


def inhg_to_hpa(altimeter_inhg: Any) -> Any:
    """Convert inches of mercury to hPa."""
    return np.asarray(altimeter_inhg, dtype=float) * INHG_TO_HPA


def _wind_dir(value: Any) -> float:
    """METAR wind direction in degrees; variable ("VRB") or missing -> NaN."""
    if value is None:
        return math.nan
    if isinstance(value, str):
        text = value.strip().upper()
        if text in {"", "VRB", "VAR", "N/A"}:
            return math.nan
        try:
            value = float(text)
        except ValueError:
            return math.nan
    try:
        direction = float(value)
    except (TypeError, ValueError):
        return math.nan
    return direction if math.isfinite(direction) else math.nan


def parse_metars(payload: list[dict]) -> pd.DataFrame:
    """Convert aviationweather.gov JSON METAR records to a tidy table."""
    columns = [
        "station", "report_time_utc", "temp_c", "dewpoint_c", "altimeter_hpa",
        "altimeter_inhg", "wind_from_deg", "wind_speed_kt",
    ]
    rows = []
    for item in payload or []:
        if not isinstance(item, dict):
            continue
        report_time = item.get("reportTime")
        altim = item.get("altim")
        try:
            altim_hpa = float(altim)
        except (TypeError, ValueError):
            altim_hpa = math.nan
        rows.append({
            "station": str(item.get("icaoId") or "").upper() or None,
            "report_time_utc": (
                pd.Timestamp(report_time, tz="UTC") if report_time else pd.NaT
            ),
            "temp_c": pd.to_numeric(item.get("temp"), errors="coerce"),
            "dewpoint_c": pd.to_numeric(item.get("dewp"), errors="coerce"),
            "altimeter_hpa": altim_hpa,
            "altimeter_inhg": float(hpa_to_inhg(altim_hpa)) if math.isfinite(
                altim_hpa
            ) else math.nan,
            "wind_from_deg": _wind_dir(item.get("wdir")),
            "wind_speed_kt": pd.to_numeric(item.get("wspd"), errors="coerce"),
        })
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows, columns=columns)
    df["report_time_utc"] = pd.to_datetime(df["report_time_utc"], utc=True)
    return df


def fetch_live_metars(
    stations: list[str], hours: int = 3, timeout: int = 30
) -> pd.DataFrame:
    """Recent METARs for a list of ICAO stations (last `hours` hours)."""
    params = {
        "ids": ",".join(s.upper() for s in stations),
        "format": "json",
        "hours": hours,
    }
    resp = requests.get(
        AVIATION_WEATHER_URL, params=params, headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_metars(resp.json())


def nearest_metar(
    metars: pd.DataFrame, when: Any, station: str | None = None,
    max_minutes: int = NEAREST_REPORT_MINUTES,
) -> pd.Series | None:
    """Nearest METAR report to `when` (UTC), optionally for one station."""
    if metars is None or metars.empty:
        return None
    df = metars
    if station is not None and "station" in df.columns:
        df = df[df["station"].astype(str).str.upper() == station.upper()]
    if df.empty:
        return None
    times = pd.to_datetime(df["report_time_utc"], utc=True)
    target = pd.Timestamp(when, tz="UTC") if pd.Timestamp(when).tzinfo is None else (
        pd.Timestamp(when).tz_convert("UTC")
    )
    delta = (times - target).abs()
    idx = delta.idxmin()
    if delta.loc[idx] > pd.Timedelta(minutes=max_minutes):
        return None
    return df.loc[idx]


def park_air_density(
    park: pd.Series | dict, temp_c: float, dewpoint_c: float, altimeter_hpa: float
) -> float:
    """Air density at a park from Celsius temp/dewpoint and hPa altimeter.

    Requires the park's elevation_ft; raises a clear error if it is blank.
    """
    elevation_ft = require_park_field(park, "elevation_ft")
    temp_f = temp_c * 9.0 / 5.0 + 32.0
    dewpoint_f = dewpoint_c * 9.0 / 5.0 + 32.0
    altimeter_inhg = float(hpa_to_inhg(altimeter_hpa))
    return float(density_from_metar(temp_f, dewpoint_f, altimeter_inhg, elevation_ft))


def density_from_live_metar(park: pd.Series | dict, metar: pd.Series | dict) -> float:
    """Air density at a park from one parsed aviationweather METAR row."""
    return park_air_density(
        park,
        float(metar["temp_c"]),
        float(metar["dewpoint_c"]),
        float(metar["altimeter_hpa"]),
    )


def park_norm_density(park: pd.Series | dict, metars: pd.DataFrame) -> float:
    """Mean air density across a set of METAR rows for a park."""
    if metars is None or metars.empty:
        raise ValueError("No METAR reports available to compute a park norm")
    values = [
        density_from_live_metar(park, row)
        for _, row in metars.iterrows()
        if pd.notna(row.get("temp_c"))
        and pd.notna(row.get("dewpoint_c"))
        and pd.notna(row.get("altimeter_hpa"))
    ]
    if not values:
        raise ValueError("METAR reports lack temperature, dewpoint or altimeter values")
    return float(np.mean(values))
