"""Pull Statcast pitch data with pybaseball and cache it locally.

MLB's terms allow this data to be stored for personal, non-commercial use
only and prohibit redistribution. Everything written here lands under data/,
which is git-ignored: never commit it or publish it.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

# Columns the project uses. Keeping the cache narrow keeps it fast.
COLUMNS = [
    "game_pk", "game_date", "home_team", "away_team", "inning", "inning_topbot",
    "at_bat_number", "pitch_number", "pitcher", "batter", "player_name", "p_throws", "stand",
    "pitch_type", "release_speed", "release_spin_rate", "spin_axis",
    "pfx_x", "pfx_z", "plate_x", "plate_z", "release_extension",
    "description", "events", "delta_run_exp",
]


def fetch_pitcher(player_id: int, start: date, end: date) -> pd.DataFrame:
    from pybaseball import cache, statcast_pitcher

    cache.enable()
    df = statcast_pitcher(start.isoformat(), end.isoformat(), player_id)
    return df[[c for c in COLUMNS if c in df.columns]].copy()


def cache_month(year: int, month: int, out_dir: Path) -> Path:
    """Every pitch in one calendar month, cached as Parquet."""
    from pybaseball import cache, statcast

    cache.enable()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"statcast_{year}_{month:02d}.parquet"
    if path.exists():
        return path
    start = date(year, month, 1)
    end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
    df = statcast(start.isoformat(), end.isoformat())
    df[[c for c in COLUMNS if c in df.columns]].to_parquet(path, index=False)
    return path
