"""Match every pitch to the latest METAR at or before its time.

The per-pitch weather layer (weather/join.py) works one park at a time. This
module adds the batch version used by scripts/match_pitches_to_metars.py: join
each pitch to its venue's primary METAR station, fall back to the backup
station when the primary has no observation within tolerance, and keep the raw
METAR row (prefixed metar_*) plus the standard observation and derived weather
columns.

Pitches without a usable timestamp or station stay in the output with empty
match/weather fields, so the result has exactly one row per input pitch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ingest.gamefeed import parse_roof_closed
from .density import air_density, density_ratio
from .join import WIND_COLS, WX_COLS, pitch_times
from .observations import STANDARD_COLUMNS, from_metar
from .wind import field_components

PITCH_COLS = ["game_pk", "at_bat_number", "pitch_number", "inning", "inning_topbot"]
GAME_COLS = [
    "game_pk", "start_utc", "station", "backup_station", "elevation_ft",
    "cf_bearing_deg", "roof", "roof_closed",
]
METAR_COLS = ["station", "valid", "tmpf", "dwpf", "alti"]
METAR_NUMERIC = ["tmpf", "dwpf", "alti", "drct", "sknt"]
RAW_METAR = ["metar_station", "metar_valid_utc"]
MATCH_COLS = [
    *STANDARD_COLUMNS, *RAW_METAR, "metar_age_min",
    "air_density", "density_ratio", *WIND_COLS,
]


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _station_obs(raw: pd.DataFrame, elevation_ft: float, station: str) -> pd.DataFrame:
    """Standard observations plus raw METAR columns for one station."""
    station = station.upper()
    s = raw[raw["station"].astype(str).str.upper() == station].copy()
    s["valid"] = pd.to_datetime(s["valid"], utc=True, errors="coerce")
    s = s[s["valid"].notna()].copy()
    for col in METAR_NUMERIC:
        if col not in s:
            s[col] = np.nan
        s[col] = pd.to_numeric(s[col], errors="coerce")
    if s.empty:
        return pd.DataFrame(columns=[*STANDARD_COLUMNS, *RAW_METAR])
    s["valid"] = s["valid"].astype("datetime64[ns, UTC]")
    s = s.sort_values("valid")
    obs = from_metar(s, elevation_ft, station)
    obs["metar_valid_utc"] = s["valid"].to_numpy()
    obs["metar_station"] = station
    for col in s.columns:
        if col not in ("valid", "station"):
            obs[f"metar_{col}"] = s[col].to_numpy()
    return obs


def _merge_station(work: pd.DataFrame, idx: pd.Index, obs: pd.DataFrame,
                   tolerance: pd.Timedelta) -> None:
    if obs.empty or len(idx) == 0:
        return
    obs = obs.sort_values("obs_time_utc").reset_index(drop=True)
    obs["obs_time_utc"] = obs["obs_time_utc"].astype("datetime64[ns, UTC]")
    left = work.loc[idx, ["_row_id", "pitch_time_utc"]].sort_values("pitch_time_utc")
    left["pitch_time_utc"] = left["pitch_time_utc"].astype("datetime64[ns, UTC]")
    matched = pd.merge_asof(
        left, obs, left_on="pitch_time_utc", right_on="obs_time_utc",
        direction="backward", tolerance=tolerance,
    )
    matched = matched[matched["obs_time_utc"].notna()].set_index("_row_id")
    if matched.empty:
        return
    for col in obs.columns:
        if col in work.columns:
            work.loc[matched.index, col] = matched[col]


def match_pitches_to_metars(
    pitches: pd.DataFrame,
    games: pd.DataFrame,
    metars: pd.DataFrame,
    tolerance: str | pd.Timedelta = "2h",
    exact_times: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach the latest METAR at or before each pitch, with backup-station fallback.

    pitches: pitch rows; needs PITCH_COLS (and optional pitch_time_utc).
    games: one row per game with GAME_COLS; station is the primary IEM station and
        backup_station is optional. roof is one of open/umbrella/retractable/dome;
        roof_closed is a nullable boolean (missing = unknown).
    metars: IEM METAR rows (station, valid, tmpf, dwpf, alti, drct, sknt, ...).
    exact_times: optional (game_pk, at_bat_number, pitch_number, pitch_time_utc).
    """
    _require(pitches, PITCH_COLS, "pitches")
    _require(games, GAME_COLS, "games")
    _require(metars, METAR_COLS, "metars")
    tol = pd.Timedelta(tolerance)
    if tol <= pd.Timedelta(0):
        raise ValueError("tolerance must be positive")

    out = pitches.copy().reset_index(drop=True)
    out["_row_id"] = np.arange(len(out))
    orig_cols = [c for c in out.columns if c != "_row_id"]

    schedule = games[["game_pk", "start_utc"]].copy()
    schedule["start_utc"] = pd.to_datetime(schedule["start_utc"], utc=True, errors="coerce")
    time_input = out[["game_pk", "at_bat_number", "pitch_number", "inning", "inning_topbot"]]
    computed = pitch_times(time_input, schedule, exact_times)
    if "pitch_time_utc" in out:
        existing = pd.to_datetime(out["pitch_time_utc"], utc=True, errors="coerce")
        existing = existing.astype("datetime64[ns, UTC]")
        computed = existing.where(existing.notna(), computed)
    out["pitch_time_utc"] = computed.astype("datetime64[ns, UTC]").to_numpy()

    g = games[GAME_COLS].copy()
    g["start_utc"] = pd.to_datetime(g["start_utc"], utc=True, errors="coerce")
    work = out.merge(g, on="game_pk", how="left", validate="many_to_one")
    work.index = work["_row_id"]

    metar_extra = [f"metar_{c}" for c in metars.columns if c not in ("valid", "station")]
    match_cols = list(dict.fromkeys([*MATCH_COLS, *metar_extra]))
    timestamp_cols = {"obs_time_utc", "metar_valid_utc"}
    text_cols = {"source", "metar_station"}
    for col in match_cols:
        if col not in work.columns:
            if col in timestamp_cols:
                work[col] = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns, UTC]")
            elif col in text_cols:
                work[col] = pd.Series(pd.NA, index=work.index, dtype="object")
            else:
                work[col] = np.nan
    work["elevation_ft"] = pd.to_numeric(work["elevation_ft"], errors="coerce")
    work["cf_bearing_deg"] = pd.to_numeric(work["cf_bearing_deg"], errors="coerce")

    can_match = (work["pitch_time_utc"].notna() & work["station"].notna()
                 & work["elevation_ft"].notna())
    for (station, elevation), idx in work.loc[can_match].groupby(
            ["station", "elevation_ft"], sort=False).groups.items():
        obs = _station_obs(metars, float(elevation), str(station))
        _merge_station(work, idx, obs, tol)

    needs_backup = (can_match & work["obs_time_utc"].isna() & work["backup_station"].notna()
                    & work["backup_station"].astype(str).str.upper().ne(
                        work["station"].astype(str).str.upper()))
    for (station, elevation), idx in work.loc[needs_backup].groupby(
            ["backup_station", "elevation_ft"], sort=False).groups.items():
        obs = _station_obs(metars, float(elevation), str(station))
        _merge_station(work, idx, obs, tol)

    matched = work["obs_time_utc"].notna()
    work["metar_age_min"] = (
        (work["pitch_time_utc"] - pd.to_datetime(work["obs_time_utc"], utc=True))
        .dt.total_seconds() / 60.0
    )
    work["air_density"] = air_density(
        work["temp_c"], work["dewpoint_c"], work["station_pressure_hpa"])
    work["density_ratio"] = density_ratio(work["air_density"])
    o, c, p = field_components(
        work["wind_from_deg"], work["wind_speed_mph"], work["cf_bearing_deg"])
    work["wind_out_mph"], work["wind_cross_mph"], work["wind_pitch_axis_mph"] = o, c, p
    work.loc[~matched, WX_COLS] = np.nan

    roof = work["roof"].fillna("open").astype(str).str.lower()
    roof_closed = parse_roof_closed(work["roof_closed"])
    closed = roof_closed.fillna(False).astype(bool)
    unknown = roof_closed.isna()
    work.loc[(roof == "umbrella") & closed, WIND_COLS] = 0.0
    work.loc[(roof == "retractable") & (closed | unknown), WX_COLS] = np.nan
    work.loc[roof == "dome", WX_COLS] = np.nan

    keep = list(dict.fromkeys([*orig_cols, "pitch_time_utc", *match_cols]))
    return work.loc[:, [c for c in keep if c in work.columns]].sort_index().reset_index(drop=True)
