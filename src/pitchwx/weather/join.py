"""Attach game-time weather to every pitch.

Pitch timestamps are approximated from first pitch plus an inning offset.
With hourly METARs finer timing adds nothing; once on-site observations
arrive every minute, swap in the per-pitch timestamps from the MLB Stats
API live feed.
"""

from __future__ import annotations

import pandas as pd

from .density import air_density, density_ratio
from .wind import field_components

MINUTES_PER_HALF_INNING = 9.5  # about a 2h50m nine-inning game


def approx_pitch_time(pitches: pd.DataFrame, schedule: pd.DataFrame) -> pd.Series:
    df = pitches.merge(schedule[["game_pk", "start_utc"]], on="game_pk", how="left")
    half = (df["inning"] - 1) * 2 + (df["inning_topbot"].str.lower() == "bot").astype(int)
    return df["start_utc"] + pd.to_timedelta(half * MINUTES_PER_HALF_INNING, unit="min")


def attach_weather(pitches: pd.DataFrame, schedule: pd.DataFrame, obs: pd.DataFrame,
                   park: pd.Series, tolerance: str = "2h") -> pd.DataFrame:
    """Join each pitch to the latest observation at or before its approximate time.

    `obs` is in the standard format (weather/observations.py) for this park.
    `park` is one row of parks.csv.
    """
    out = pitches.copy()
    out["pitch_time_utc"] = (approx_pitch_time(out, schedule).set_axis(out.index)
                             .astype("datetime64[ns, UTC]"))
    out = out[out["pitch_time_utc"].notna()].sort_values("pitch_time_utc")
    wx = obs.assign(obs_time_utc=obs["obs_time_utc"].astype("datetime64[ns, UTC]"))
    wx = wx.sort_values("obs_time_utc")
    out = pd.merge_asof(out, wx, left_on="pitch_time_utc", right_on="obs_time_utc",
                        direction="backward", tolerance=pd.Timedelta(tolerance))

    out["air_density"] = air_density(out["temp_c"], out["dewpoint_c"],
                                     out["station_pressure_hpa"])
    out["density_ratio"] = density_ratio(out["air_density"])
    o, c, p = field_components(out["wind_from_deg"], out["wind_speed_mph"],
                               park["cf_bearing_deg"])
    out["wind_out_mph"], out["wind_cross_mph"], out["wind_pitch_axis_mph"] = o, c, p

    roof = str(park.get("roof", "open")).lower()
    if roof != "open" and not out["source"].fillna("").str.startswith("onsite").all():
        # Airport observations say nothing about conditions under a closed roof.
        cols = ["air_density", "density_ratio", "wind_out_mph", "wind_cross_mph",
                "wind_pitch_axis_mph"]
        out.loc[~out["source"].fillna("").str.startswith("onsite"), cols] = float("nan")
    return out
