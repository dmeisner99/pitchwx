"""Build one pregame air and pitch-movement report per LIDOM game."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import unicodedata
from collections.abc import Callable
from contextlib import suppress
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from pitchwx.lidom import config, expectation, narrate, notify, statsapi, weather
from pitchwx.weather.wind import field_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lidom_backfill import _fallback_station_elevations  # noqa: E402

logger = logging.getLogger(__name__)

PITCH_GROUPS = {
    "FF": "Four-seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider",
    "ST": "Sweeper", "SV": "Sweeper", "CU": "Curveball", "KC": "Curveball",
    "CS": "Curveball", "CH": "Changeup", "FS": "Splitter", "FO": "Splitter",
}

MAX_PITCH_LINES = 3  # a starter's most-used pitch types, to keep the message short

FINISHED_STATUSES = {"Final", "Completed Early", "Postponed", "Cancelled", "Canceled"}


REPORT_LEAD = timedelta(minutes=80)  # how long before first pitch a report goes out
RECHECK = timedelta(minutes=20)      # look for schedule changes while waiting
RETRY = timedelta(minutes=5)         # wait before retrying a report that could not be sent


def open_games(schedule: pd.DataFrame, sent: set[int], now: datetime) -> pd.DataFrame:
    """Games that have not started, finished or been reported yet."""
    if schedule is None or schedule.empty:
        return pd.DataFrame(columns=schedule.columns if schedule is not None else [])
    starts = pd.to_datetime(schedule["start_utc"], utc=True, errors="coerce")
    status = schedule["status"].fillna("").astype(str)
    mask = (starts.gt(pd.Timestamp(now)) & ~status.isin(FINISHED_STATUSES)
            & ~schedule["game_pk"].astype(int).isin(sent))
    return schedule.loc[mask].copy().reset_index(drop=True)


def read_sent(path: Path, day: date) -> set[int]:
    """Games already reported on this date, from the sent file."""
    if not path.exists():
        return set()
    saved = json.loads(path.read_text(encoding="utf-8"))
    return set(saved["sent"]) if saved.get("date") == day.isoformat() else set()


def watch(
    day: date,
    sent_path: Path,
    max_wait: timedelta,
    send: Callable[[pd.DataFrame, datetime], set[int]],
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Wait for each of the day's games and report it about 80 minutes before it starts.

    GitHub starts scheduled jobs late or not at all, so the job can begin at any time that
    day. Returns "done", or "handoff" when the next report is due after this job must end.
    """
    deadline = clock() + max_wait
    sent = read_sent(sent_path, day)
    while True:
        now = clock()
        try:
            games = open_games(statsapi.schedule(day), sent, now)
        except requests.RequestException as exc:
            logger.warning("Schedule not available: %s", type(exc).__name__)
            if now + RETRY > deadline:
                return "handoff"
            sleep(RETRY.total_seconds())
            continue
        if games.empty:
            return "done"
        due_at = pd.to_datetime(games["start_utc"], utc=True) - REPORT_LEAD
        due = games[due_at <= pd.Timestamp(now)]
        if not due.empty:
            done = send(due, now)
            if done:
                sent |= done
                sent_path.write_text(json.dumps({"date": day.isoformat(), "sent": sorted(sent)}),
                                     encoding="utf-8")
            if len(done) == len(due):
                continue
            pause = RETRY
        else:
            wake = due_at.min().to_pydatetime()
            if wake > deadline:
                return "handoff"
            pause = min(wake - now, RECHECK)
        if now + pause > deadline:
            return "handoff"
        sleep(max(pause.total_seconds(), 1.0))


def latest_complete_metar(
    metars: pd.DataFrame, station: str,
) -> pd.Series | None:
    """Latest complete report for one station."""
    if metars is None or metars.empty:
        return None
    df = metars[metars["station"].astype(str).str.upper() == station.upper()].copy()
    required = ["temp_c", "dewpoint_c", "altimeter_hpa"]
    for column in required:
        if column not in df:
            df[column] = np.nan
    df = df.dropna(subset=required)
    if df.empty:
        return None
    times = pd.to_datetime(df["report_time_utc"], utc=True, errors="coerce")
    df = df.assign(_time=times).dropna(subset=["_time"])
    if df.empty:
        return None
    return df.sort_values("_time").iloc[-1]


def resolve_live_air(
    park: pd.Series,
    metars: pd.DataFrame,
    now: datetime,
    data_dir: Path,
) -> dict[str, Any]:
    """Choose the primary or backup live report and calculate park density."""
    primary = latest_complete_metar(metars, str(park["station"]))
    backup = None
    backup_station = park.get("backup_station")
    if primary is not None:
        report_age = abs(
            pd.Timestamp(primary["report_time_utc"]) - pd.Timestamp(now).tz_convert("UTC")
        )
        if report_age > timedelta(minutes=90) and backup_station:
            backup = latest_complete_metar(metars, str(backup_station))
    elif backup_station:
        backup = latest_complete_metar(metars, str(backup_station))

    metar = primary if backup is None or primary is not None else backup
    station_used = primary["station"] if primary is not None else (
        backup["station"] if backup is not None else None
    )
    if backup is not None and primary is not None and backup_station:
        # Primary is only replaced when it is older than 90 minutes.
        age = abs(
            pd.Timestamp(primary["report_time_utc"]) - pd.Timestamp(now).tz_convert("UTC")
        )
        if age > timedelta(minutes=90):
            metar = backup
            station_used = backup["station"]
    if metar is None:
        raise ValueError(f"No complete live METAR for park {park.get('park')}")

    park_elevation = park.get("elevation_ft")
    elevation_source = "park"
    if pd.isna(park_elevation):
        elevation_source = "station"
        cache = data_dir / "station_elevations.json"
        elevations = _fallback_station_elevations()
        if cache.exists():
            with suppress(OSError, ValueError, TypeError):
                elevations.update(json.loads(cache.read_text(encoding="utf-8")))
        elevation_ft = elevations.get(str(station_used).upper())
        if elevation_ft is None:
            raise ValueError(
                f"LIDOM park {park.get('park')!r} and station {station_used!r} "
                "do not provide elevation_ft"
            )
    else:
        elevation_ft = float(park_elevation)

    rho = weather.park_air_density(
        {"park": park["park"], "elevation_ft": elevation_ft},
        float(metar["temp_c"]),
        float(metar["dewpoint_c"]),
        float(metar["altimeter_hpa"]),
    )
    temp_f = float(metar["temp_c"]) * 9.0 / 5.0 + 32.0
    dewpoint_f = float(metar["dewpoint_c"]) * 9.0 / 5.0 + 32.0
    return {
        "station": str(station_used),
        "report_time_utc": str(pd.Timestamp(metar["report_time_utc"]).isoformat()),
        "temp_f": round(temp_f, 1),
        "dewpoint_f": round(dewpoint_f, 1),
        "altimeter_inhg": round(float(metar["altimeter_inhg"]), 2),
        "rho": float(rho),
        "elevation_ft": elevation_ft,
        "elevation_source": elevation_source,
        "wind_from_deg": metar.get("wind_from_deg"),
        "wind_speed_kt": metar.get("wind_speed_kt"),
    }


def park_norm(data_dir: Path, season: int, venue_id: int) -> tuple[float | None, int, bool]:
    """Park mean density and number of distinct game rows in the season."""
    path = data_dir / f"lidom_game_air_{season}.parquet"
    if not path.exists():
        return None, 0, True
    df = pd.read_parquet(path)
    if "rho" not in df or "venue_id" not in df:
        return None, 0, True
    rows = df[pd.to_numeric(df["venue_id"], errors="coerce") == int(venue_id)]
    rows = rows[pd.to_numeric(rows["rho"], errors="coerce").notna()]
    if rows.empty:
        return None, 0, True
    norm = float(rows["rho"].mean())
    count = int(rows["game_pk"].nunique()) if "game_pk" in rows else int(len(rows))
    return norm, count, count < 10


def pitch_type_name(raw: str) -> str:
    """Use movement-channel pitch-type names in reports."""
    return PITCH_GROUPS.get(str(raw), str(raw))


def _plain(text: Any) -> str:
    """Lower-case text without accents, for matching typed names."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def apply_starters(
    schedule: pd.DataFrame, text: str | None, baselines: pd.DataFrame,
) -> pd.DataFrame:
    """Fill probable starters typed as "Aguilas=Luis Pena; Licey=Albert Abreu".

    The Stats API lists no probable starters for LIDOM, so they are entered by hand.
    """
    if not (text or "").strip():
        return schedule
    out = schedule.copy()
    for side in ("home", "away"):
        for suffix in ("_probable_pitcher", "_probable_pitcher_id"):
            column = f"{side}{suffix}"
            out[column] = out[column].astype(object) if column in out else None
    known = {} if baselines.empty else {
        _plain(name): int(pid)
        for pid, name in baselines[["pitcher_id", "pitcher_name"]].itertuples(index=False)
    }
    for entry in filter(None, (part.strip() for part in text.split(";"))):
        team, sep, name = (part.strip() for part in entry.partition("="))
        hits = 0
        if sep and team and name:
            for side in ("home", "away"):
                mask = out[f"{side}_team"].map(_plain).str.contains(_plain(team), regex=False)
                out.loc[mask, f"{side}_probable_pitcher"] = name
                out.loc[mask, f"{side}_probable_pitcher_id"] = known.get(_plain(name))
                hits += int(mask.sum())
        if not hits:
            raise SystemExit("Could not read --starters; use Team=Pitcher; Team=Pitcher "
                             "with teams that play on this date")
    return out


def starter_facts(
    game: pd.Series,
    baselines: pd.DataFrame,
    dair_pct: float | None,
    coef: float,
) -> list[dict[str, Any]]:
    """Build facts for the home and away probable starters."""
    facts = []
    for side in ("home", "away"):
        id_column = f"{side}_probable_pitcher_id"
        name_column = f"{side}_probable_pitcher"
        pitcher_id = game.get(id_column)
        name = game.get(name_column)
        item: dict[str, Any] = {
            "side": side,
            "probable_pitcher_id": (
                int(pitcher_id) if pd.notna(pitcher_id) else None
            ),
            "probable_pitcher_name": None if pd.isna(name) else str(name),
            "pitch_lines": [],
        }
        if pd.isna(pitcher_id):
            item["status"] = ("probable starter not announced" if pd.isna(name)
                              else "no LIDOM baseline yet")
            facts.append(item)
            continue
        pitcher_rows = baselines[
            pd.to_numeric(baselines["pitcher_id"], errors="coerce") == int(pitcher_id)
        ] if not baselines.empty else baselines
        if pitcher_rows.empty:
            item["status"] = "no LIDOM baseline yet"
            facts.append(item)
            continue
        item["status"] = "baseline available"
        if "pitches" in pitcher_rows:
            pitcher_rows = pitcher_rows.sort_values("pitches", ascending=False)
        for _, row in pitcher_rows.head(MAX_PITCH_LINES).iterrows():
            baseline = float(row["baseline_movement_in"])
            if dair_pct is None:
                expected = baseline
                change_in = 0.0
                change_pct = 0.0
            else:
                expected = expectation.expected_movement(baseline, dair_pct, coef=coef)
                change_in = expected - baseline
                change_pct = (change_in / baseline * 100.0) if baseline else 0.0
            item["pitch_lines"].append({
                "pitch_type": pitch_type_name(row["pitch_type"]),
                "baseline_movement_in": round(baseline, 1),
                "expected_movement_in": round(expected, 1),
                "change_in": round(change_in, 1),
                "change_pct": round(change_pct, 1),
                "baseline_velocity_mph": round(float(row["baseline_speed_mph"]), 1),
            })
        if not item["pitch_lines"]:
            item["status"] = "no LIDOM baseline yet"
        facts.append(item)
    return facts


def build_wind(park: pd.Series, live: dict[str, Any]) -> dict[str, Any]:
    """Wind facts, using field-relative components when orientation is known."""
    speed_mph = float(live["wind_speed_kt"]) * weather.KNOTS_TO_MPH if pd.notna(
        live["wind_speed_kt"]
    ) else 0.0
    direction = live["wind_from_deg"]
    result: dict[str, Any] = {
        "speed_mph": round(speed_mph, 1),
        "from_deg": None if pd.isna(direction) else round(float(direction), 1),
    }
    bearing = park.get("cf_bearing_deg")
    if pd.isna(bearing):
        result["field_relative_available"] = False
        result["note"] = "field-relative wind unavailable until cf_bearing_deg is filled"
        return result
    from_deg = float(direction) if pd.notna(direction) else float("nan")
    out, cross, pitch_axis = field_components(
        from_deg, speed_mph, float(bearing)
    )
    result.update({
        "field_relative_available": True,
        "out_mph": round(float(out), 1),
        "cross_mph": round(float(cross), 1),
        "pitch_axis_mph": round(float(pitch_axis), 1),
    })
    return result


def build_report_facts(
    game: pd.Series,
    live: dict[str, Any],
    park: pd.Series,
    norm_rho: float | None,
    norm_games: int,
    thin_norm: bool,
    baselines: pd.DataFrame,
    coef: float,
) -> dict[str, Any]:
    """Build the rounded, already-computed facts object for one game."""
    dair_pct = (
        (live["rho"] / norm_rho - 1.0) * 100.0
        if norm_rho is not None and norm_rho != 0
        else None
    )
    local = pd.Timestamp(game["start_utc"]).tz_convert("America/Santo_Domingo")
    # Starters pitched at several parks, so compare tonight with the league-wide density.
    ref_rho = baselines.attrs.get("ref_rho")
    starter_dair = (live["rho"] / ref_rho - 1.0) * 100.0 if ref_rho else dair_pct
    facts: dict[str, Any] = {
        "park": park["park"],
        "venue_id": int(park["venue_id"]),
        "local_date": local.date().isoformat(),
        "local_time": local.strftime("%I:%M %p").lstrip("0"),
        "station": live["station"],
        "report_time_utc": live["report_time_utc"],
        "temp_f": live["temp_f"],
        "dewpoint_f": live["dewpoint_f"],
        "altimeter_inhg": live["altimeter_inhg"],
        "rho": round(live["rho"], 3),
        "dair_pct": None if dair_pct is None else round(dair_pct, 1),
        "movement_change_pct": None if dair_pct is None else round(coef * dair_pct, 1),
        "norm_games": norm_games,
        "thin_norm": thin_norm,
        "elevation_source": live["elevation_source"],
        "wind": build_wind(park, live),
        "coefficient_used": round(coef, 2),
        "starters": starter_facts(game, baselines, starter_dair, coef),
    }
    if live["elevation_source"] == "park":
        facts["mlb_context"] = {
            "sea_level_pct": round((live["rho"] / config.MLB_SEA_LEVEL_RHO - 1.0) * 100.0, 1),
            "coors_pct": round((live["rho"] / config.COORS_RHO - 1.0) * 100.0, 1),
        }
    return facts


def infer_season(day: date) -> int:
    """Infer winter-league season label from the local official date."""
    return day.year if day.month >= 10 else day.year - 1


def _public_log(message: str) -> None:
    print(message)


def send_reports(
    games: pd.DataFrame, day: date, season: int, data_dir: Path, now: datetime,
    starters: str = "", dry_run: bool = False,
) -> set[int]:
    """Build and send one report per game; return the games that were sent."""
    public = os.environ.get("GITHUB_ACTIONS") is not None
    webhook = os.environ.get("ALERT_WEBHOOK_URL")
    stations = sorted(
        {str(s).upper() for s in games.merge(
            config.load_lidom_parks()[["venue_id", "station", "backup_station"]],
            on="venue_id", how="left",
        )[["station", "backup_station"]].stack() if pd.notna(s)}
    )
    metars = weather.fetch_live_metars(stations)
    try:
        baselines = expectation.load_season_baselines(season, data_dir)
    except SystemExit as exc:
        if public:
            logger.warning("%s", exc)
        baselines = pd.DataFrame()
    coef = config.movement_coefficient()
    games = apply_starters(games, starters, baselines)

    sent: set[int] = set()
    narration_paths: set[str] = set()
    for _, game in games.iterrows():
        if str(game.get("status") or "") in FINISHED_STATUSES:
            continue
        try:
            park = config.park_by_venue(game["venue_id"])
            live = resolve_live_air(park, metars, now, data_dir)
            norm_rho, norm_games, thin_norm = park_norm(
                data_dir, season, int(game["venue_id"])
            )
            facts = build_report_facts(
                game, live, park, norm_rho, norm_games, thin_norm, baselines, coef
            )
        except (KeyError, ValueError, OSError) as exc:
            logger.warning("Skipping game %s: %s", game.get("game_pk"), exc)
            continue

        narration = narrate.narrate(facts)
        narration_paths.add(narration.path)
        text = narrate.narration_text(narration)
        try:
            # In Actions the text is never printed, because the logs are public.
            if (webhook or not public) and notify.send_message(
                text, webhook_url=webhook, dry_run=dry_run or not webhook
            ):
                sent.add(int(game["game_pk"]))
        except requests.RequestException as exc:
            # The error text can contain the webhook address, so log only its type.
            logger.warning("Message for game %s not sent: %s",
                           game.get("game_pk"), type(exc).__name__)

        if not public:
            out = data_dir / "pregame" / day.isoformat() / f"{int(game['game_pk'])}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps({"facts": facts, "text": text}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    if public:
        if not webhook:
            _public_log("no webhook configured")
        _public_log(f"messages sent: {len(sent)}")
        for path in sorted(narration_paths):
            _public_log(f"narration path: {path}")
    return sent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Local official date YYYY-MM-DD")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Report every remaining game now")
    mode.add_argument("--watch", action="store_true",
                      help="Wait, and report each game about 80 minutes before it starts")
    parser.add_argument("--sent-file", type=Path, default=Path("pregame_sent.json"),
                        help="Where --watch remembers which games it has reported")
    parser.add_argument("--max-hours", type=float, default=5.25,
                        help="Longest time --watch may run before handing over")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--data", default=config.data_dir())
    parser.add_argument("--season", type=int)
    parser.add_argument("--starters", default="",
                        help='Probable starters, e.g. "Aguilas=Luis Pena; Licey=Albert Abreu"')
    args = parser.parse_args(argv)

    day = date.fromisoformat(args.date)
    season = args.season or infer_season(day)
    data_dir = Path(args.data)
    public = os.environ.get("GITHUB_ACTIONS") is not None

    if args.watch:
        if not os.environ.get("ALERT_WEBHOOK_URL"):
            _public_log("no webhook configured")
            return 0
        outcome = watch(
            day, args.sent_file, timedelta(hours=args.max_hours),
            lambda games, now: send_reports(games, day, season, data_dir, now),
        )
        _public_log(f"watch finished: {outcome}")
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as handle:
                handle.write(f"handoff={'true' if outcome == 'handoff' else 'false'}\n")
        return 0

    now = datetime.now(timezone.utc)
    schedule = statsapi.schedule(day)
    selected = schedule if args.all else open_games(schedule, set(), now)
    if public:
        _public_log(f"games selected: {len(selected)}")
    if not selected.empty:
        send_reports(selected, day, season, data_dir, now, args.starters, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
