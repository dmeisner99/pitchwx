"""Attach game-time weather to every pitch.

Pitch times come from the MLB live feed when available (exact to the
second) and otherwise from first pitch plus an inning offset.

Roof handling (parks.csv `roof`):
- open:      airport observations apply.
- umbrella:  the roof covers but doesn't enclose the park (T-Mobile Park),
             so outside air density applies either way; when the roof is
             closed, field-level wind is blocked and set to zero.
- retractable / dome: airport observations say nothing about conditions
             under a closed roof, so those pitches are left blank unless
             on-site observations exist. Retractable parks with the roof
             open (per the game feed) are treated as open; a missing roof
             state counts as unknown, not open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .density import air_density, density_ratio
from .wind import field_components

MINUTES_PER_HALF_INNING = 9.5  # about a 2h50m nine-inning game
WIND_COLS = ["wind_out_mph", "wind_cross_mph", "wind_pitch_axis_mph"]
WX_COLS = ["air_density", "density_ratio", *WIND_COLS]


def approx_pitch_time(pitches: pd.DataFrame, schedule: pd.DataFrame) -> pd.Series:
    df = pitches.merge(schedule[["game_pk", "start_utc"]], on="game_pk", how="left")
    half = (df["inning"] - 1) * 2 + (df["inning_topbot"].str.lower() == "bot").astype(int)
    return df["start_utc"] + pd.to_timedelta(half * MINUTES_PER_HALF_INNING, unit="min")


def pitch_times(pitches: pd.DataFrame, schedule: pd.DataFrame,
                exact_times: pd.DataFrame | None = None) -> pd.Series:
    """Pitch timestamps: exact feed times when given, else first pitch + inning offset."""
    approx = approx_pitch_time(pitches, schedule).set_axis(pitches.index)
    approx = approx.astype("datetime64[ns, UTC]")
    if exact_times is None or exact_times.empty:
        return approx
    keys = ["game_pk", "at_bat_number", "pitch_number"]
    exact = pitches[keys].merge(
        exact_times.assign(pitch_time_utc=exact_times["pitch_time_utc"]
                           .astype("datetime64[ns, UTC]")),
        on=keys, how="left")["pitch_time_utc"].set_axis(pitches.index)
    return exact.fillna(approx)


def attach_weather(pitches: pd.DataFrame, schedule: pd.DataFrame, obs: pd.DataFrame,
                   park: pd.Series, tolerance: str = "2h",
                   exact_times: pd.DataFrame | None = None,
                   games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join each pitch to the latest observation at or before its time.

    obs          standard-format observations for this park (weather/observations.py)
    park         one row of parks.csv
    exact_times  optional, from ingest.gamefeed.pitch_times()
    games        optional, from ingest.gamefeed.game_context(): roof_closed and the
                 feed's cf_bearing_deg, which override parks.csv when present
    """
    out = pitches.copy()
    out["pitch_time_utc"] = pitch_times(out, schedule, exact_times)
    out = out[out["pitch_time_utc"].notna()].sort_values("pitch_time_utc")
    wx = obs.assign(obs_time_utc=obs["obs_time_utc"].astype("datetime64[ns, UTC]"))
    out = pd.merge_asof(out, wx.sort_values("obs_time_utc"), left_on="pitch_time_utc",
                        right_on="obs_time_utc", direction="backward",
                        tolerance=pd.Timedelta(tolerance))

    if games is not None and not games.empty:
        out = out.merge(games[["game_pk", "roof_closed", "cf_bearing_deg"]]
                        .rename(columns={"cf_bearing_deg": "feed_bearing"}),
                        on="game_pk", how="left")
    else:
        out["roof_closed"] = np.nan
        out["feed_bearing"] = np.nan
    bearing = out["feed_bearing"].fillna(park.get("cf_bearing_deg", np.nan))

    out["air_density"] = air_density(out["temp_c"], out["dewpoint_c"],
                                     out["station_pressure_hpa"])
    out["density_ratio"] = density_ratio(out["air_density"])
    o, c, p = field_components(out["wind_from_deg"], out["wind_speed_mph"], bearing)
    out["wind_out_mph"], out["wind_cross_mph"], out["wind_pitch_axis_mph"] = o, c, p

    roof = str(park.get("roof", "open")).lower()
    onsite = out["source"].fillna("").str.startswith("onsite")
    closed = out["roof_closed"].astype("boolean").fillna(False).astype(bool)
    if roof == "umbrella":
        out.loc[closed & ~onsite, WIND_COLS] = 0.0
    elif roof == "retractable":
        unknown = out["roof_closed"].isna()
        out.loc[(closed | unknown) & ~onsite, WX_COLS] = np.nan
    elif roof == "dome":
        out.loc[~onsite, WX_COLS] = np.nan
    return out.drop(columns=["feed_bearing"])
