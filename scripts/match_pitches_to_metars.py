"""Match every pitch in pitchwx-data to its corresponding METAR.

The pitch data lives in the private pitchwx-data repository. This script reads
that checkout (or explicit file/folder paths), matches each pitch to the latest
METAR at or before its estimated pitch time, and writes one row per pitch with
the matched raw METAR (metar_*), standard observation, air-density, and
field-relative wind columns.

Auto-discovery under --data:
  pitches          statcast_<year>_pitches.parquet, falling back per year to
                   statcast_<year>_regular_season.parquet or statcast_<year>_pa.parquet
                   (or *pitches* files if no statcast_* files exist)
  game details     game_details*.csv (first_pitch_utc, venue, elevation, bearing, roof)
  METARs           *metar*.csv (station, valid, tmpf, dwpf, alti, drct, sknt, ...)
  venue stations   venue_stations*.csv (venue_name -> station, backup_station)

Pitch timestamps come from exact_times (--exact-times) or a pitch_time_utc column
when present; otherwise they use first pitch plus the half-inning estimate in
weather/join.py. Each pitch uses its venue's primary airport station, falling back
to the backup station when no primary observation is within --tolerance (default
2h). Roof handling follows weather/join.py: retractable-roof pitches are left with
blank derived weather unless the roof is known open, and closed umbrella roofs
zero the wind. Raw matched METAR fields stay populated even when derived weather
is blanked.

Usage:
    python scripts/match_pitches_to_metars.py --data ../pitchwx-data --out outputs
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pitchwx.ingest.gamefeed import parse_roof_closed
from pitchwx.parks import load_parks, park_for
from pitchwx.weather.match import match_pitches_to_metars

PITCH_KEYS = ["game_pk", "at_bat_number", "pitch_number"]
PITCH_REQUIRED = [*PITCH_KEYS, "inning", "inning_topbot"]
GAME_REQUIRED = ["game_pk", "first_pitch_utc", "venue_name"]
METAR_REQUIRED = ["station", "valid", "tmpf", "dwpf", "alti"]


def _walk(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.exists():
        return []
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]


def discover_pitch_files(root: Path) -> list[Path]:
    """Canonical Statcast pitch files, preferring every-pitch files per season."""
    by_year: dict[int, dict[str, Path]] = {}
    custom: list[Path] = []
    for p in _walk(root):
        if p.suffix not in {".parquet", ".csv"}:
            continue
        m = re.fullmatch(r"statcast_(\d{4})_(pitches|regular_season|pa)", p.stem)
        if m:
            by_year.setdefault(int(m.group(1)), {}).setdefault(m.group(2), p)
        elif "pitches" in p.stem.lower():
            custom.append(p)
    if by_year:
        chosen = []
        for kinds in by_year.values():
            for kind in ("pitches", "regular_season", "pa"):
                if kind in kinds:
                    chosen.append(kinds[kind])
                    break
        return sorted(chosen)
    return sorted(custom)


def discover_game_details(root: Path) -> list[Path]:
    return [p for p in _walk(root)
            if p.suffix == ".csv" and p.stem.startswith("game_details")]


def discover_metars(root: Path) -> list[Path]:
    return [p for p in _walk(root)
            if p.suffix == ".csv" and "metar" in p.stem.lower()
            and not p.stem.lower().startswith("venue_stations")]


def discover_venue_stations(root: Path) -> list[Path]:
    return [p for p in _walk(root)
            if p.suffix == ".csv" and p.stem.startswith("venue_stations")]


def _collect(values: list[Path] | None, data: Path, finder) -> list[Path]:
    if not values:
        return finder(data)
    paths: list[Path] = []
    for value in values:
        paths.extend(finder(value) if value.is_dir() else [value])
    return sorted(dict.fromkeys(paths))


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"file not found: {path}")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_pitches(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = _read(path)
        missing = [c for c in PITCH_REQUIRED if c not in df.columns]
        if missing:
            raise SystemExit(f"{path} is missing pitch columns: {', '.join(missing)}")
        frames.append(df)
    if not frames:
        raise SystemExit("no pitch files found")
    pitches = pd.concat(frames, ignore_index=True)
    if all(c in pitches.columns for c in PITCH_KEYS):
        pitches = pitches.drop_duplicates(PITCH_KEYS, keep="first").reset_index(drop=True)
    return pitches


def load_game_details(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = _read(path)
        if df.empty:
            continue
        missing = [c for c in GAME_REQUIRED if c not in df.columns and c != "first_pitch_utc"]
        if "first_pitch_utc" not in df.columns and "start_utc" not in df.columns:
            missing.append("first_pitch_utc (or start_utc)")
        if missing:
            raise SystemExit(f"{path} is missing game-detail columns: {', '.join(missing)}")
        frames.append(df)
    if not frames:
        raise SystemExit("no game detail files found")
    games = pd.concat(frames, ignore_index=True).drop_duplicates("game_pk", keep="last")
    if "start_utc" not in games.columns:
        games["start_utc"] = games["first_pitch_utc"]
    games["start_utc"] = pd.to_datetime(games["start_utc"], utc=True, errors="coerce")
    roof_raw = (games["roof_closed"] if "roof_closed" in games.columns
                else pd.Series(np.nan, index=games.index))
    games["roof_closed"] = parse_roof_closed(roof_raw)
    for col in ("venue_elevation_ft", "cf_bearing_deg"):
        games[col] = pd.to_numeric(games.get(col, np.nan), errors="coerce")
    return games.reset_index(drop=True)


def load_metars(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = _read(path)
        if df.empty:
            continue
        missing = [c for c in METAR_REQUIRED if c not in df.columns]
        if missing:
            raise SystemExit(f"{path} is missing METAR columns: {', '.join(missing)}")
        frames.append(df)
    if not frames:
        raise SystemExit("no METAR files found")
    metars = pd.concat(frames, ignore_index=True)
    metars["station"] = metars["station"].astype(str).str.strip().str.upper()
    metars["valid"] = pd.to_datetime(metars["valid"], utc=True, errors="coerce")
    metars = metars[metars["valid"].notna() & metars["station"].ne("")].copy()
    for col in ("tmpf", "dwpf", "alti", "drct", "sknt", "gust", "relh", "mslp"):
        if col in metars.columns:
            metars[col] = pd.to_numeric(metars[col], errors="coerce")
    return metars.drop_duplicates(["station", "valid"], keep="last").reset_index(drop=True)


def load_venue_stations(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = _read(path)
        if df.empty:
            continue
        missing = [c for c in ("venue_name", "station") if c not in df.columns]
        if missing:
            raise SystemExit(f"{path} is missing venue-station columns: {', '.join(missing)}")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["venue_name", "station", "backup_station"])
    stations = pd.concat(frames, ignore_index=True).drop_duplicates("venue_name", keep="last")
    if "backup_station" not in stations.columns:
        stations["backup_station"] = np.nan
    return stations.reset_index(drop=True)


def _game_metadata(games: pd.DataFrame, pitches: pd.DataFrame,
                   venue_stations: pd.DataFrame) -> pd.DataFrame:
    """Normalize game rows to the station/park fields weather.match needs."""
    g = games.copy().reset_index(drop=True)
    for col in ("home_team", "game_date"):
        if col in pitches.columns and col not in g.columns:
            g[col] = g["game_pk"].map(pitches.groupby("game_pk")[col].first())
    if "venue_name" not in g.columns:
        g["venue_name"] = np.nan
    if "venue_elevation_ft" not in g.columns:
        g["venue_elevation_ft"] = np.nan
    if "cf_bearing_deg" not in g.columns:
        g["cf_bearing_deg"] = np.nan
    if "roof_type" not in g.columns:
        g["roof_type"] = np.nan
    if "roof_closed" not in g.columns:
        g["roof_closed"] = pd.Series(pd.NA, index=g.index, dtype="boolean")

    parks = load_parks()
    by_name = parks.drop_duplicates("park").set_index("park")
    seasons = (pd.to_datetime(g["game_date"], errors="coerce").dt.year
               if "game_date" in g.columns else pd.Series(np.nan, index=g.index))
    if not venue_stations.empty:
        vs = venue_stations.drop_duplicates("venue_name").set_index("venue_name")
        stations = g["venue_name"].map(vs["station"])
        backups = g["venue_name"].map(vs.get("backup_station", pd.Series(np.nan, index=vs.index)))
    else:
        stations = pd.Series(np.nan, index=g.index)
        backups = pd.Series(np.nan, index=g.index)

    rows: list[dict] = []
    park_cache: dict[tuple[str, int], pd.Series | None] = {}
    for i, row in g.iterrows():
        park_row = None
        home, season = row.get("home_team"), seasons.iloc[i]
        if pd.notna(home) and pd.notna(season):
            key = (str(home), int(season))
            if key not in park_cache:
                try:
                    park_cache[key] = park_for(*key)
                except KeyError:
                    park_cache[key] = None
            park_row = park_cache[key]
        venue = row.get("venue_name")
        if park_row is None and pd.notna(venue) and venue in by_name.index:
            park_row = by_name.loc[venue]

        station = stations.iloc[i]
        if pd.isna(station) and park_row is not None:
            station = park_row["station"]
        elevation = row.get("venue_elevation_ft", np.nan)
        if pd.isna(elevation) and park_row is not None:
            elevation = park_row["elevation_ft"]
        bearing = row.get("cf_bearing_deg", np.nan)
        if pd.isna(bearing) and park_row is not None:
            bearing = park_row.get("cf_bearing_deg", np.nan)
        roof = None if park_row is None else str(park_row["roof"]).lower()
        if not roof:
            rt = "" if pd.isna(row.get("roof_type", np.nan)) else str(row["roof_type"]).lower()
            if "retract" in rt:
                roof = "retractable"
            elif "dome" in rt or "fixed" in rt:
                roof = "dome"
            else:
                roof = "open"
        rows.append({
            "game_pk": row["game_pk"],
            "start_utc": row["start_utc"],
            "station": station,
            "backup_station": backups.iloc[i],
            "elevation_ft": elevation,
            "cf_bearing_deg": bearing,
            "roof": roof,
            "roof_closed": row["roof_closed"],
        })
    return pd.DataFrame(rows, columns=[
        "game_pk", "start_utc", "station", "backup_station", "elevation_ft",
        "cf_bearing_deg", "roof", "roof_closed",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("../pitchwx-data"),
                    help="pitchwx-data checkout (default: ../pitchwx-data)")
    ap.add_argument("--pitches", type=Path, nargs="+", help="explicit pitch files or folders")
    ap.add_argument("--game-details", type=Path, nargs="+",
                    help="explicit game_details*.csv files or folders")
    ap.add_argument("--metars", type=Path, nargs="+", help="explicit METAR CSV files or folders")
    ap.add_argument("--venue-stations", type=Path, nargs="+",
                    help="explicit venue_stations*.csv files or folders")
    ap.add_argument("--exact-times", type=Path,
                    help="optional parquet/csv with game_pk, at_bat_number, pitch_number, "
                         "pitch_time_utc")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--tolerance", default="2h",
                    help="max age of a matching METAR (default: 2h)")
    args = ap.parse_args()

    if not args.data.exists() and not (args.pitches and args.game_details and args.metars):
        raise SystemExit(f"pitchwx-data checkout not found at {args.data}; pass --data PATH")

    pitch_paths = _collect(args.pitches, args.data, discover_pitch_files)
    game_paths = _collect(args.game_details, args.data, discover_game_details)
    metar_paths = _collect(args.metars, args.data, discover_metars)
    station_paths = _collect(args.venue_stations, args.data, discover_venue_stations)
    if not pitch_paths:
        raise SystemExit(f"no pitch files found under {args.data}")
    if not game_paths:
        raise SystemExit(f"no game_details*.csv files found under {args.data}")
    if not metar_paths:
        raise SystemExit(f"no METAR files found under {args.data}")

    print(f"pitch files: {len(pitch_paths)}; game detail files: {len(game_paths)}; "
          f"METAR files: {len(metar_paths)}")
    pitches = load_pitches(pitch_paths)
    games = load_game_details(game_paths)
    metars = load_metars(metar_paths)
    venue_stations = load_venue_stations(station_paths)
    exact_times = None
    if args.exact_times:
        exact_times = _read(args.exact_times)
        missing = [c for c in [*PITCH_KEYS, "pitch_time_utc"] if c not in exact_times.columns]
        if missing:
            raise SystemExit(f"{args.exact_times} is missing columns: {', '.join(missing)}")
        exact_times = exact_times.assign(
            pitch_time_utc=pd.to_datetime(exact_times["pitch_time_utc"], utc=True,
                                          errors="coerce"))

    meta = _game_metadata(games, pitches, venue_stations)
    out = match_pitches_to_metars(
        pitches, meta, metars, tolerance=args.tolerance, exact_times=exact_times)
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "pitches_with_metars.parquet"
    out.to_parquet(out_path, index=False)

    matched = out["obs_time_utc"].notna()
    print(f"{len(out):,} pitches; {matched.sum():,} matched ({matched.mean():.1%})")
    if matched.any():
        print("matched by station:", out.loc[matched, "metar_station"].value_counts().to_dict())
        age = out.loc[matched, "metar_age_min"]
        print(f"match age minutes: median {age.median():.1f}, p95 {age.quantile(0.95):.1f}")
    if (~matched).any():
        print(f"unmatched pitches: {(~matched).sum():,}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
