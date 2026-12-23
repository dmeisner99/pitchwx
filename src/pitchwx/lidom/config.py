"""LIDOM identifiers and park configuration.

Park elevation, coordinates and center-field bearing are intentionally blank
in `data/lidom_parks.csv` until the owner fills them in. Code that needs a
blank value raises a clear error naming the missing field.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from importlib.resources import files

import pandas as pd

LIDOM_SPORT_ID = 17
LIDOM_LEAGUE_ID = 131
LIDOM_GAME_TYPES = "R,L"
DEFAULT_MOVEMENT_COEF = 1.00
MIN_PITCH_TYPE_BASELINE = 25

# Game-time MLB outdoor density baselines used only as context in LIDOM reports.
# 1.190 kg/m3 is the mean for outdoor MLB parks below 100 ft elevation, 2022-2026
# (4,092 games). 0.982 kg/m3 is Coors Field over the same period (403 games).
MLB_SEA_LEVEL_RHO = 1.190
COORS_RHO = 0.982

PARK_COLUMNS = [
    "venue_id", "park", "city", "teams", "station", "backup_station",
    "elevation_ft", "home_lat", "home_lon", "cf_bearing_deg", "roof", "notes",
]
NUMERIC_PARK_FIELDS = ["venue_id", "elevation_ft", "home_lat", "home_lon", "cf_bearing_deg"]


@lru_cache(maxsize=1)
def load_lidom_parks() -> pd.DataFrame:
    """LIDOM parks, one row per venue; blank optional fields become NaN."""
    with files("pitchwx.data").joinpath("lidom_parks.csv").open() as f:
        df = pd.read_csv(f)
    for col in NUMERIC_PARK_FIELDS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def park_by_venue(venue_id: int | str) -> pd.Series:
    """One park row by MLB Stats API venue id."""
    parks = load_lidom_parks()
    try:
        vid = int(venue_id)
    except (TypeError, ValueError) as exc:
        raise KeyError(f"Unknown LIDOM venue id: {venue_id!r}") from exc
    hit = parks[parks["venue_id"] == vid]
    if hit.empty:
        raise KeyError(f"Unknown LIDOM venue id: {vid}")
    return hit.iloc[0]


def require_park_field(park: pd.Series | dict, field: str) -> float:
    """Return a required numeric park value or fail with a clear message."""
    value = park.get(field)
    name = park.get("park", park.get("venue_id", "unknown park"))
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(
            f"LIDOM park {name!r} is missing {field!r}; "
            "fill it in src/pitchwx/data/lidom_parks.csv"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"LIDOM park {name!r} has an invalid {field!r} value {value!r}; "
            "fill it in src/pitchwx/data/lidom_parks.csv"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"LIDOM park {name!r} is missing {field!r}; "
            "fill it in src/pitchwx/data/lidom_parks.csv"
        )
    return number


def movement_coefficient() -> float:
    """Movement change per 1% denser air (default 1.00, env override)."""
    raw = os.environ.get("PITCHWX_MOVEMENT_COEF")
    if raw is None or raw == "":
        return DEFAULT_MOVEMENT_COEF
    return float(raw)


def data_dir() -> str:
    """Private data directory for Stats API outputs (never committed)."""
    return os.environ.get("PITCHWX_DATA_DIR", "data_private")
