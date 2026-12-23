"""Backfill one LIDOM season's pitches and game weather into private Parquet files.

Stats API data is written only under the private output directory (default
PITCHWX_DATA_DIR or ./data_private), never committed or uploaded publicly.
Raw feeds are saved gzipped so the backfill is resumable and re-parseable.

Usage:
    export PITCHWX_DATA_DIR=~/pitchwx_data_private
    python scripts/lidom_backfill.py --season 2026
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

from pitchwx.ingest.metar import fetch_metars
from pitchwx.lidom import config, pitches, statsapi
from pitchwx.weather.density import density_from_metar

logger = logging.getLogger(__name__)

IEM_STATIONS_URL = "https://mesonet.agron.iastate.edu/geojson/network/DO__ASOS.geojson"
USER_AGENT = "pitchwx/0.1 (+https://github.com/dmeisner99/pitchwx; LIDOM research)"
M_TO_FT = 3.28084
WEATHER_TOLERANCE_MIN = 90
MIN_NORM_GAMES = 10
FINAL_STATUSES = ("Final", "Completed Early")
SUSPENDED_GAP_HOURS = 3
IEM_RETRY_DELAYS_S = (10, 30, 90)
STATION_PAUSE_S = 4.0
REFETCH_CACHED_TAIL_DAYS = 2

# Checked 2026-12-23, in metres (used if the IEM station list cannot be fetched).
FALLBACK_STATION_ELEVATION_M = {
    "MDJB": 30.0,
    "MDSD": 18.0,
    "MDST": 173.2,
    "MDLR": 67.9,
    "MDCY": 10.0,
}

METAR_COLUMNS = ["station", "valid", "tmpf", "dwpf", "alti", "drct", "sknt", "gust"]
AIR_COLUMNS = [
    "station", "air_source", "metar_time_utc", "temp_f", "dewpoint_f",
    "altimeter_inhg", "rho", "dair_pct", "elevation_ft", "elevation_source",
    "thin_norm",
]
GAME_COLUMNS = [
    "game_pk", "official_date", "start_utc", "first_pitch_utc", "venue_id",
    "home_team", "away_team", "game_type", "weather_temp_f", "weather_wind",
    "weather_condition",
]
GAME_AIR_COLUMNS = [
    "game_pk", "air_segment", "venue_id", "first_pitch_utc",
] + AIR_COLUMNS


def filter_final_games(
    schedule: pd.DataFrame, game_types: tuple[str, ...] = ("R", "L")
) -> pd.DataFrame:
    """Keep completed games of the requested types, one row per game_pk.

    "Completed Early" covers rain-shortened official games; "Postponed" is
    skipped. Suspended games can appear on both the original and resumption
    dates, so duplicate game_pk rows are dropped.
    """
    if schedule is None:
        return pd.DataFrame()
    if schedule.empty:
        return schedule.copy()
    mask = (
        schedule["status"].astype(str).str.strip().isin(list(FINAL_STATUSES))
        & schedule["game_type"].isin(list(game_types))
        & schedule["game_pk"].notna()
    )
    out = schedule.loc[mask].copy()
    return out.drop_duplicates(subset=["game_pk"], keep="first").reset_index(drop=True)


def raw_feed_path(raw_dir: Path | str, game_pk: int) -> Path:
    return Path(raw_dir) / f"{int(game_pk)}.json.gz"


def save_raw_feed(game_pk: int, feed: dict, raw_dir: Path | str) -> Path:
    """Write one raw feed as gzipped JSON in the private raw directory."""
    path = raw_feed_path(raw_dir, game_pk)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(feed, fh, separators=(",", ":"))
    return path


def load_raw_feed(game_pk: int, raw_dir: Path | str) -> dict:
    """Read a saved raw feed."""
    path = raw_feed_path(raw_dir, game_pk)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def get_game_feed(
    game_pk: int,
    raw_dir: Path | str,
    refetch: bool = False,
    fetcher: Callable[[int], dict] | None = None,
) -> dict:
    """Use a saved raw feed when present; fetch and save it only when needed."""
    path = raw_feed_path(raw_dir, game_pk)
    if path.exists() and not refetch:
        return load_raw_feed(game_pk, raw_dir)
    fetch = fetcher or statsapi.feed
    feed = fetch(int(game_pk))
    save_raw_feed(game_pk, feed, raw_dir)
    return feed


def _fallback_station_elevations() -> dict[str, float]:
    return {station: metres * M_TO_FT
            for station, metres in FALLBACK_STATION_ELEVATION_M.items()}


def fetch_iem_station_elevations(timeout: int = 30) -> dict[str, float]:
    """Fetch DO__ASOS station elevations (metres in GeoJSON) and convert to feet."""
    resp = requests.get(
        IEM_STATIONS_URL, headers={"User-Agent": USER_AGENT}, timeout=timeout
    )
    resp.raise_for_status()
    payload = resp.json()
    found: dict[str, float] = {}
    for feature in payload.get("features", []) or []:
        if not isinstance(feature, dict):
            continue
        props = feature.get("properties") or {}
        station = feature.get("id") or props.get("sid") or props.get("station")
        elevation_m = props.get("elevation")
        if not station or elevation_m is None:
            continue
        try:
            elevation_ft = float(elevation_m) * M_TO_FT
        except (TypeError, ValueError):
            continue
        if math.isfinite(elevation_ft):
            found[str(station).upper()] = elevation_ft
    return found


def load_station_elevations(out_dir: Path | str, timeout: int = 30) -> dict[str, float]:
    """Station elevation lookup in feet, cached once under the private output dir."""
    out_path = Path(out_dir)
    cache_path = out_path / "station_elevations.json"
    elevations = _fallback_station_elevations()
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                for station, value in cached.items():
                    try:
                        elevations[str(station).upper()] = float(value)
                    except (TypeError, ValueError):
                        continue
            return elevations
        except (OSError, ValueError):
            logger.warning("Could not read cached station elevations; refetching")
    try:
        fetched = fetch_iem_station_elevations(timeout=timeout)
    except (requests.RequestException, ValueError, TypeError) as exc:
        logger.warning("IEM station elevation fetch failed (%s); using fallback values", exc)
        return elevations
    if not fetched:
        logger.warning("IEM station elevation list was empty; using fallback values")
        return elevations
    elevations.update(fetched)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(elevations, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        logger.warning("Could not cache station elevations at %s", cache_path)
    return elevations


def _date_range(start: date, end: date) -> list[date]:
    if end < start:
        return []
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _contiguous_ranges(days: list[date]) -> list[tuple[date, date]]:
    if not days:
        return []
    ordered = sorted(days)
    ranges: list[tuple[date, date]] = []
    first = previous = ordered[0]
    for day in ordered[1:]:
        if day == previous + timedelta(days=1):
            previous = day
            continue
        ranges.append((first, previous))
        first = previous = day
    ranges.append((first, previous))
    return ranges


def _is_retryable_iem_error(exc: Exception) -> bool:
    """429, 5xx and connection/timeout errors from the IEM archive are retryable."""
    if isinstance(exc, requests.exceptions.HTTPError):
        status = getattr(exc.response, "status_code", None)
        return status == 429 or (status is not None and 500 <= status < 600)
    return isinstance(
        exc,
        (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
         requests.exceptions.ChunkedEncodingError, ConnectionError, TimeoutError),
    )


def fetch_metars_with_retry(
    station: str,
    start: date,
    end: date,
    fetcher: Callable[[str, date, date], pd.DataFrame] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    delays: tuple[float, ...] = IEM_RETRY_DELAYS_S,
) -> pd.DataFrame:
    """Fetch IEM METARs, retrying 429/5xx/connection errors with 10, 30, 90 s backoff."""
    fetch = fetcher or fetch_metars
    last_error: Exception | None = None
    for delay in (*delays, 0.0):
        try:
            return fetch(station, start, end)
        except Exception as exc:  # noqa: BLE001 - classified below
            if not _is_retryable_iem_error(exc):
                raise
            last_error = exc
            if delay:
                logger.warning(
                    "IEM request for %s (%s..%s) failed (%s); retrying in %ss",
                    station, start, end, exc, delay,
                )
                sleep(delay)
    raise RuntimeError(
        f"IEM METAR fetch failed for station {station} ({start}..{end}) "
        f"after {len(delays) + 1} attempts: {last_error}"
    ) from last_error


def update_weather_cache(
    station: str,
    season: int,
    cache_dir: Path | str,
    start: date,
    end: date,
    refresh: bool = False,
    fetcher: Callable[[str, date, date], pd.DataFrame] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Load or update one station's season METAR cache, fetching only needed days.

    The last two cached days are always refetched so reports added later on an
    in-progress day are picked up. New rows replace old rows at the same
    timestamp.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    station = station.upper()
    path = cache_dir / f"{station}_{season}.parquet"
    fetch = fetcher or (lambda s, a, b: fetch_metars_with_retry(s, a, b, sleep=sleep))

    existing = None
    if path.exists() and not refresh:
        try:
            existing = pd.read_parquet(path)
        except (OSError, ValueError):
            logger.warning("Could not read METAR cache %s; refetching", path)
            existing = None

    covered: set[date] = set()
    if existing is not None and not existing.empty and "valid" in existing.columns:
        existing = existing.copy()
        existing["valid"] = pd.to_datetime(existing["valid"], utc=True, errors="coerce")
        covered = set(existing["valid"].dropna().dt.date)
    if covered and not refresh:
        # Drop the most recent cached days from "covered" so they are fetched again.
        for day in sorted(covered)[-REFETCH_CACHED_TAIL_DAYS:]:
            covered.discard(day)
    missing = [day for day in _date_range(start, end) if day not in covered]

    frames: list[pd.DataFrame] = []
    if existing is not None and not existing.empty and not refresh:
        frames.append(existing)
    fetched_any = refresh or existing is None
    for range_start, range_end in _contiguous_ranges(missing):
        new = fetch(station, range_start, range_end)
        fetched_any = True
        if new is not None and not new.empty:
            frames.append(new)

    if not frames:
        combined = pd.DataFrame(columns=METAR_COLUMNS)
    else:
        combined = pd.concat(frames, ignore_index=True)
        if "valid" in combined.columns:
            combined["valid"] = pd.to_datetime(combined["valid"], utc=True, errors="coerce")
            combined = combined.drop_duplicates(subset=["valid"], keep="last")
            combined = combined.sort_values("valid")
        combined = combined.reset_index(drop=True)

    if fetched_any or not path.exists():
        combined.to_parquet(path, index=False)
    return combined


def _all_park_stations() -> list[str]:
    parks = config.load_lidom_parks()
    stations: set[str] = set()
    for column in ("station", "backup_station"):
        if column not in parks.columns:
            continue
        for value in parks[column]:
            name = _station_name(value)
            if name:
                stations.add(name)
    return sorted(stations)


def _station_name(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    return text


def _utc_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _valid_metar_rows(metars: pd.DataFrame | None) -> pd.DataFrame:
    if metars is None or metars.empty:
        return pd.DataFrame(columns=METAR_COLUMNS)
    if not {"valid", "tmpf", "dwpf", "alti"} <= set(metars.columns):
        return pd.DataFrame(columns=METAR_COLUMNS)
    df = metars.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    for col in ("tmpf", "dwpf", "alti"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["valid", "tmpf", "dwpf", "alti"])


def nearest_metar_report(
    metars: pd.DataFrame | None,
    when: Any,
    max_minutes: int = WEATHER_TOLERANCE_MIN,
) -> pd.Series | None:
    """Nearest complete report (temp, dew point, altimeter) within `max_minutes`."""
    df = _valid_metar_rows(metars)
    target = _utc_timestamp(when)
    if df.empty or target is None:
        return None
    delta = (df["valid"] - target).abs()
    idx = delta.idxmin()
    if delta.loc[idx] > pd.Timedelta(minutes=max_minutes):
        return None
    return df.loc[idx]


def resolve_park_elevation(
    park: pd.Series | dict,
    station_elevations: dict[str, float],
    warned_parks: set[str] | None = None,
) -> tuple[float, str]:
    """Park elevation in feet, falling back to the primary station elevation."""
    warned = warned_parks if warned_parks is not None else set()
    park_elevation = pd.to_numeric(park.get("elevation_ft"), errors="coerce")
    if pd.notna(park_elevation):
        return float(park_elevation), "park"
    primary = _station_name(park.get("station"))
    name = park.get("park", park.get("venue_id", "unknown park"))
    if primary is None or primary not in station_elevations:
        raise ValueError(
            f"LIDOM park {name!r} has no elevation_ft and station {primary!r} "
            "has no station elevation"
        )
    key = str(park.get("venue_id", name))
    if key not in warned:
        warned.add(key)
        logger.warning(
            "LIDOM park %s has blank elevation_ft; using %s station elevation %.1f ft. "
            "Absolute rho is provisional until lidom_parks.csv is filled in.",
            name, primary, station_elevations[primary],
        )
    return float(station_elevations[primary]), "station"


def _empty_air(station: str | None = None, source: str = "none") -> dict[str, Any]:
    return {
        "station": station,
        "air_source": source,
        "metar_time_utc": pd.NaT,
        "temp_f": np.nan,
        "dewpoint_f": np.nan,
        "altimeter_inhg": np.nan,
        "rho": np.nan,
    }


def match_game_weather(
    park: pd.Series | dict,
    when: Any,
    metars_by_station: dict[str, pd.DataFrame],
    elevation_ft: float,
) -> dict[str, Any]:
    """Match a game's first pitch to primary/backup METAR weather and density."""
    primary = _station_name(park.get("station"))
    backup = _station_name(park.get("backup_station"))
    for station, source in ((primary, "primary"), (backup, "backup")):
        if not station:
            continue
        report = nearest_metar_report(metars_by_station.get(station), when)
        if report is None:
            continue
        temp_f = float(report["tmpf"])
        dewpoint_f = float(report["dwpf"])
        altimeter_inhg = float(report["alti"])
        rho = float(density_from_metar(
            temp_f, dewpoint_f, altimeter_inhg, elevation_ft
        ))
        return {
            "station": station,
            "air_source": source,
            "metar_time_utc": pd.Timestamp(report["valid"]),
            "temp_f": temp_f,
            "dewpoint_f": dewpoint_f,
            "altimeter_inhg": altimeter_inhg,
            "rho": rho,
        }
    return _empty_air()


def compute_dair_pct(games: pd.DataFrame) -> pd.DataFrame:
    """Add dair_pct versus each park's season mean rho and a thin_norm flag."""
    out = games.copy()
    if out.empty:
        out["dair_pct"] = pd.Series(dtype=float)
        out["thin_norm"] = pd.Series(dtype=bool)
        return out
    if "rho" in out.columns:
        out["rho"] = pd.to_numeric(out["rho"], errors="coerce")
    else:
        out["rho"] = np.nan
    out["dair_pct"] = np.nan
    park_mean = out.groupby("venue_id")["rho"].transform("mean")
    valid = park_mean.notna() & out["rho"].notna()
    out.loc[valid, "dair_pct"] = (
        out.loc[valid, "rho"] / park_mean.loc[valid] - 1.0
    ) * 100.0
    valid_counts = out.assign(
        _has_rho=out["rho"].notna()
    ).groupby("venue_id")["_has_rho"].transform("sum")
    out["thin_norm"] = valid_counts < MIN_NORM_GAMES
    return out


def assign_game_air(
    games: pd.DataFrame,
    weather_by_station: dict[str, pd.DataFrame],
    parks: pd.DataFrame | None = None,
    station_elevations: dict[str, float] | None = None,
    warned_parks: set[str] | None = None,
) -> pd.DataFrame:
    """Attach matched METAR air, elevation and dair_pct to game rows."""
    parks = config.load_lidom_parks() if parks is None else parks
    station_elevations = (
        {} if station_elevations is None else station_elevations
    )
    warned = warned_parks if warned_parks is not None else set()
    parks_by_id = {
        int(row["venue_id"]): row
        for _, row in parks.iterrows()
        if pd.notna(row.get("venue_id"))
    }
    out = games.copy()
    if out.empty:
        for col in AIR_COLUMNS:
            if col not in out.columns:
                out[col] = pd.Series(dtype=object if col in {
                    "station", "air_source", "elevation_source"
                } else float)
        return compute_dair_pct(out)

    air_rows = []
    for _, game in out.iterrows():
        venue_id = game.get("venue_id")
        park = parks_by_id.get(int(venue_id)) if pd.notna(venue_id) else None
        when = game.get("first_pitch_utc")
        if pd.isna(when):
            when = game.get("start_utc")
        if park is None:
            logger.warning("Unknown LIDOM venue_id %s; leaving air columns empty", venue_id)
            air = _empty_air()
            air["elevation_ft"] = np.nan
            air["elevation_source"] = None
        else:
            elevation_ft, elevation_source = resolve_park_elevation(
                park, station_elevations, warned
            )
            air = match_game_weather(park, when, weather_by_station, elevation_ft)
            air["elevation_ft"] = elevation_ft
            air["elevation_source"] = elevation_source
        air_rows.append(air)
    air_df = pd.DataFrame(air_rows, index=out.index)
    for col in AIR_COLUMNS:
        if col in air_df.columns:
            out[col] = air_df[col]
        elif col not in out.columns:
            out[col] = np.nan
    return compute_dair_pct(out)


def assign_air_segments(
    pitches_df: pd.DataFrame, max_gap_hours: float = SUSPENDED_GAP_HOURS
) -> pd.DataFrame:
    """Number air segments within each game, splitting at gaps over max_gap_hours."""
    out = pitches_df.copy()
    if out.empty:
        out["air_segment"] = pd.Series(dtype=int)
        return out
    out["air_segment"] = 0
    if "start_time_utc" not in out.columns:
        return out
    gap_limit = pd.Timedelta(hours=max_gap_hours)
    for _, group in out.groupby("game_pk", sort=False):
        times = pd.to_datetime(group["start_time_utc"], utc=True, errors="coerce")
        order = times.sort_values(kind="mergesort").index
        sorted_times = times.loc[order]
        gaps = sorted_times.diff()
        segment = (gaps > gap_limit).fillna(False).cumsum()
        out.loc[order, "air_segment"] = segment.astype(int).to_numpy()
    return out


def build_game_air_rows(
    games_df: pd.DataFrame, pitches_df: pd.DataFrame
) -> pd.DataFrame:
    """One row per game_pk x air_segment with that segment's first pitch time."""
    rows = []
    for _, game in games_df.iterrows():
        game_pk = game.get("game_pk")
        venue_id = game.get("venue_id")
        start_utc = game.get("start_utc")
        game_pitches = pitches_df[pitches_df["game_pk"] == game_pk]
        if game_pitches.empty:
            rows.append({
                "game_pk": game_pk, "air_segment": 0, "venue_id": venue_id,
                "first_pitch_utc": pd.NaT, "start_utc": start_utc,
            })
            continue
        for segment, group in game_pitches.groupby("air_segment", sort=True):
            rows.append({
                "game_pk": game_pk,
                "air_segment": int(segment),
                "venue_id": venue_id,
                "first_pitch_utc": pd.to_datetime(
                    group["start_time_utc"], utc=True, errors="coerce"
                ).min(),
                "start_utc": start_utc,
            })
    return pd.DataFrame(rows)


def _game_date_values(games: pd.DataFrame) -> list[date]:
    dates: list[date] = []
    if games.empty:
        return dates
    if "official_date" in games.columns:
        parsed = pd.to_datetime(games["official_date"], errors="coerce")
        dates.extend(ts.date() for ts in parsed.dropna())
    if "start_utc" in games.columns:
        parsed = pd.to_datetime(games["start_utc"], utc=True, errors="coerce")
        dates.extend(ts.date() for ts in parsed.dropna())
    return dates


def _empty_pitches() -> pd.DataFrame:
    return pd.DataFrame(columns=[*pitches.PITCH_COLUMNS, "air_segment", "season"])


def _empty_games() -> pd.DataFrame:
    return pd.DataFrame(columns=GAME_COLUMNS)


def _empty_game_air() -> pd.DataFrame:
    return pd.DataFrame(columns=GAME_AIR_COLUMNS)


def print_summary(
    pitches_df: pd.DataFrame,
    games_df: pd.DataFrame,
    game_air_df: pd.DataFrame,
    out_dir: Path | str,
) -> None:
    """Print games, pitches, tracking completeness, air sources and park counts."""
    n_games = games_df["game_pk"].nunique() if not games_df.empty else 0
    n_pitches = len(pitches_df)
    if n_pitches:
        tracking = pitches_df[["start_speed", "spin_rate", "ivb_in"]].notna().all(axis=1).mean()
    else:
        tracking = 0.0
    print(f"Saved to {out_dir}")
    print(f"Games: {n_games:,}; pitches: {n_pitches:,}")
    print(f"Pitches with speed, spin and induced vertical break: {tracking * 100:.1f}%")
    if not game_air_df.empty:
        n_air = len(game_air_df)
        sources = game_air_df["air_source"].value_counts(dropna=False)
        shares = ", ".join(
            f"{source}: {sources.get(source, 0) / n_air * 100:.1f}%"
            for source in ("primary", "backup", "none")
        )
        print(f"Game air rows: {n_air:,}; air source share: {shares}")
    if not games_df.empty:
        parks = config.load_lidom_parks().set_index("venue_id")["park"].to_dict()
        counts = games_df.groupby("venue_id").size()
        per_park = ", ".join(
            f"{int(venue_id)} {parks.get(venue_id, '')}: {int(count)}"
            for venue_id, count in counts.items()
        )
        print(f"Games per park: {per_park}")
    if not game_air_df.empty:
        if game_air_df.get("thin_norm", pd.Series(dtype=bool)).any():
            print(f"thin_norm: at least one park has fewer than {MIN_NORM_GAMES} air rows; "
                  "dair_pct is still computed.")
        if (game_air_df.get("elevation_source") == "station").any():
            print("Note: some parks used station elevation; absolute rho is provisional "
                  "until lidom_parks.csv elevation_ft is filled in.")


def run_backfill(
    season: int,
    start: date | None = None,
    end: date | None = None,
    out: Path | str | None = None,
    refresh_weather: bool = False,
    refetch: bool = False,
    *,
    fetcher: Callable[[int], dict] | None = None,
    metar_fetcher: Callable[[str, date, date], pd.DataFrame] | None = None,
    station_pause: float = STATION_PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the LIDOM backfill and write pitches, games and game-air Parquet files."""
    out_dir = Path(out if out is not None else config.data_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    metar_dir = out_dir / "metars"

    start_date = start or date(season, 10, 1)
    end_date = end or (datetime.now(timezone.utc).date() - timedelta(days=1))
    schedule = statsapi.schedule_range(start_date, end_date)
    games_schedule = filter_final_games(schedule)
    n_games = len(games_schedule)

    pitch_frames: list[pd.DataFrame] = []
    game_rows: list[dict[str, Any]] = []
    pitches_so_far = 0
    for index, (_, schedule_row) in enumerate(games_schedule.iterrows(), start=1):
        game_pk = int(schedule_row["game_pk"])
        feed = get_game_feed(game_pk, raw_dir, refetch=refetch, fetcher=fetcher)
        game_pitches = pitches.parse_feed(feed)
        if not game_pitches.empty:
            game_pitches = assign_air_segments(game_pitches)
            game_pitches["season"] = int(season)
            pitch_frames.append(game_pitches)
            first_pitch = game_pitches["start_time_utc"].min()
        else:
            first_pitch = pd.NaT
        pitches_so_far += len(game_pitches)
        game_rows.append({
            "game_pk": game_pk,
            "official_date": schedule_row.get("official_date"),
            "start_utc": schedule_row.get("start_utc"),
            "first_pitch_utc": first_pitch,
            "venue_id": schedule_row.get("venue_id"),
            "home_team": schedule_row.get("home_team"),
            "away_team": schedule_row.get("away_team"),
            "game_type": schedule_row.get("game_type"),
            "weather_temp_f": schedule_row.get("weather_temp_f"),
            "weather_wind": schedule_row.get("weather_wind"),
            "weather_condition": schedule_row.get("weather_condition"),
        })
        print(f"{index}/{n_games} games, {pitches_so_far} pitches so far", flush=True)

    if pitch_frames:
        pitches_df = pd.concat(pitch_frames, ignore_index=True)
        pitches_df = pitches_df[[*pitches.PITCH_COLUMNS, "air_segment", "season"]]
    else:
        pitches_df = _empty_pitches()

    if game_rows:
        games_df = pd.DataFrame(game_rows)
        for col in GAME_COLUMNS:
            if col not in games_df.columns:
                games_df[col] = np.nan
        games_df = games_df[GAME_COLUMNS]
        game_air_df = build_game_air_rows(games_df, pitches_df)
        air_dates = _game_date_values(game_air_df)
        game_dates = _game_date_values(games_df) + air_dates
        weather_start = date(season, 10, 1)
        weather_end = max(game_dates) if game_dates else end_date
        stations = _all_park_stations()
        weather_by_station = {}
        for i, station in enumerate(stations):
            if i and station_pause:
                sleep(station_pause)
            weather_by_station[station] = update_weather_cache(
                station, season, metar_dir, weather_start, weather_end,
                refresh=refresh_weather, fetcher=metar_fetcher, sleep=sleep,
            )
        station_elevations = load_station_elevations(out_dir)
        game_air_df = assign_game_air(
            game_air_df, weather_by_station, config.load_lidom_parks(),
            station_elevations, set(),
        )
        game_air_df = game_air_df[GAME_AIR_COLUMNS]
    else:
        games_df = _empty_games()
        game_air_df = _empty_game_air()

    pitches_path = out_dir / f"lidom_pitches_{season}.parquet"
    games_path = out_dir / f"lidom_games_{season}.parquet"
    air_path = out_dir / f"lidom_game_air_{season}.parquet"
    pitches_df.to_parquet(pitches_path, index=False)
    games_df.to_parquet(games_path, index=False)
    game_air_df.to_parquet(air_path, index=False)
    print_summary(pitches_df, games_df, game_air_df, out_dir)
    return pitches_df, games_df, game_air_df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backfill LIDOM season pitches and weather")
    parser.add_argument("--season", type=int, default=2026,
                        help="Stats API season label, e.g. 2026 for 2026-27")
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                        help="First local official date (default October 1 of season)")
    parser.add_argument("--end", type=date.fromisoformat, default=None,
                        help="Last local official date (default yesterday UTC)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Private output dir (default PITCHWX_DATA_DIR or ./data_private)")
    parser.add_argument("--refresh-weather", action="store_true",
                        help="Refetch the whole METAR season cache")
    parser.add_argument("--refetch", action="store_true",
                        help="Refetch raw feeds even when the gzipped file exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_backfill(
        season=args.season,
        start=args.start,
        end=args.end,
        out=args.out,
        refresh_weather=args.refresh_weather,
        refetch=args.refetch,
    )


if __name__ == "__main__":
    main()
