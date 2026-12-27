"""Watch LIDOM games pitch by pitch and send fastball alerts (see pitchwx.lidom.alerts)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from pitchwx.lidom import alerts, config, expectation, notify, pitches, statsapi, weather

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lidom_pregame import FINISHED_STATUSES, infer_season, resolve_live_air  # noqa: E402

logger = logging.getLogger(__name__)

POLL = timedelta(seconds=20)         # MLB's feed asks clients to wait at least 10 seconds
SCHEDULE_EVERY = timedelta(minutes=5)
AIR_EVERY = timedelta(minutes=30)
FRESH = timedelta(minutes=6)         # older alerts are noted but not sent (late start)
OPEN_EARLY = timedelta(minutes=2)

# Only what parse_feed needs for these rules: about 160 KB a game instead of 1.1 MB.
FEED_FIELDS = (
    "metaData,wait,gameData,game,pk,datetime,dateTime,status,detailedState,abstractGameState,"
    "venue,id,name,teams,home,away,liveData,plays,allPlays,about,atBatIndex,halfInning,inning,"
    "matchup,batter,batSide,code,pitcher,fullName,pitchHand,playEvents,isPitch,pitchNumber,"
    "startTime,details,type,count,balls,strikes,pitchData,startSpeed,extension,breaks,"
    "breakHorizontal,breakVerticalInduced,spinRate,spinDirection"
)


class Memory:
    """What has been handled today, kept in a small file between runs."""

    def __init__(self, path: Path, day: date) -> None:
        self.path, self.day = path, day.isoformat()
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        same = saved.get("date") == self.day
        self.seen: set[str] = set(saved.get("seen", [])) if same else set()
        self.sent: dict[str, int] = dict(saved.get("sent", {})) if same else {}

    def add(self, key: str, game_pk: int | None = None) -> None:
        self.seen.add(key)
        if game_pk is not None:
            self.sent[str(game_pk)] = self.sent.get(str(game_pk), 0) + 1
        self.path.write_text(json.dumps(
            {"date": self.day, "seen": sorted(self.seen), "sent": self.sent}), encoding="utf-8")


def short_name(team: str) -> str:
    """'Tigres del Licey' -> 'Licey', 'Aguilas Cibaenas' -> 'Aguilas'."""
    words = str(team).split()
    return words[-1] if words[-1] in ("Licey", "Escogido") else words[0]


class Monitor:
    """Follows one day's games. The clock, sleep and sender can be replaced in tests."""

    def __init__(
        self, day: date, memory: Memory, baselines: pd.DataFrame, send: Callable[[str], bool],
        air: Callable[[pd.Series], float | None],
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.day, self.memory, self.baselines, self.send = day, memory, baselines, send
        self.air, self.clock, self.sleep = air, clock, sleep
        self.air_now: dict[int, tuple[datetime, float | None]] = {}
        self.coef = config.movement_coefficient()

    def density(self, game: pd.Series) -> float | None:
        """Tonight's air against the baselines' air, refreshed every half hour."""
        pk, now = int(game["game_pk"]), self.clock()
        if pk not in self.air_now or now - self.air_now[pk][0] >= AIR_EVERY:
            try:
                value = self.air(game)
            except (requests.RequestException, ValueError, KeyError) as exc:
                logger.warning("Air for game %s not available: %s", pk, type(exc).__name__)
                value = self.air_now.get(pk, (now, None))[1]
            self.air_now[pk] = (now, value)
        return self.air_now[pk][1]

    def check(self, game: pd.Series) -> bool:
        """Read one game once and send what is new. True when the game is over."""
        feed = statsapi.feed(int(game["game_pk"]), fields=FEED_FIELDS)
        thrown = pitches.parse_feed(feed)
        status = (feed.get("gameData", {}).get("status") or {})
        if thrown.empty:
            return status.get("detailedState") in FINISHED_STATUSES
        home, away = short_name(game["home_team"]), short_name(game["away_team"])
        for alert in alerts.find_alerts(thrown, self.baselines, self.density(game), self.coef):
            if alert.key in self.memory.seen:
                continue
            if self.clock() - alert.time_utc.to_pydatetime() > FRESH:
                self.memory.add(alert.key)
            # The home team pitches in the top half.
            elif self.send(alerts.alert_text(alert, home if alert.half == "top" else away)):
                self.memory.add(alert.key, alert.game_pk)
        over = (status.get("abstractGameState") == "Final"
                or status.get("detailedState") in FINISHED_STATUSES)
        key = f"{int(game['game_pk'])}-over"
        if over and key not in self.memory.seen:
            count = self.memory.sent.get(str(int(game["game_pk"])), 0)
            if self.send(alerts.closing_text(thrown, away, home, count)):
                self.memory.add(key)
        return over

    def run(self, max_wait: timedelta) -> str:
        """Follow the day's games; "done", or "handoff" when this job must end first."""
        deadline = self.clock() + max_wait
        over: set[int] = set()
        schedule, read_at = None, None
        while True:
            now = self.clock()
            if now >= deadline:
                return "handoff"
            if read_at is None or now - read_at >= SCHEDULE_EVERY:
                try:
                    schedule, read_at = statsapi.schedule(self.day), now
                except requests.RequestException as exc:
                    logger.warning("Schedule not available: %s", type(exc).__name__)
                    if schedule is None:
                        self.sleep(60)
                        continue
            left = schedule[~schedule["game_pk"].astype(int).isin(over)]
            done = left["game_pk"].map(lambda pk: f"{int(pk)}-over" in self.memory.seen)
            called_off = left["status"].isin({"Postponed", "Cancelled", "Canceled"})
            left = left[~(done.astype(bool) | called_off)]
            if left.empty:
                return "done"
            opens = pd.to_datetime(left["start_utc"], utc=True) - OPEN_EARLY
            live = left[opens <= pd.Timestamp(now)]
            if live.empty:
                wake = opens.min().to_pydatetime()
                if wake > deadline:
                    return "handoff"
                self.sleep(max(min((wake - now).total_seconds(), 300), 1))
                continue
            for _, game in live.iterrows():
                try:
                    if self.check(game):
                        over.add(int(game["game_pk"]))
                except (requests.RequestException, ValueError, KeyError) as exc:
                    logger.warning("Game %s not read: %s", game["game_pk"], type(exc).__name__)
            self.sleep(POLL.total_seconds())


def live_air(ref_rho: float | None, data_dir: Path) -> Callable[[pd.Series], float | None]:
    """A function giving a park's current air density, in percent of the baselines' air."""
    def air(game: pd.Series) -> float | None:
        if not ref_rho:
            return None
        park = config.park_by_venue(game["venue_id"])
        stations = [str(s) for s in (park["station"], park.get("backup_station")) if pd.notna(s)]
        metars = weather.fetch_live_metars(stations)
        now = datetime.now(timezone.utc)
        return (resolve_live_air(park, metars, now, data_dir)["rho"] / ref_rho - 1.0) * 100.0
    return air


def sender(dry_run: bool) -> Callable[[str], bool]:
    """Send to the webhook; print instead when testing outside GitHub Actions."""
    webhook = os.environ.get("ALERT_WEBHOOK_URL")
    public = os.environ.get("GITHUB_ACTIONS") is not None

    def send(text: str) -> bool:
        if dry_run or not webhook:
            print("(message not printed in public logs)" if public else text, flush=True)
            return True
        try:
            return notify.send_message(text, webhook_url=webhook)
        except requests.RequestException as exc:
            # The error text can contain the webhook address, so log only its type.
            logger.warning("Message not sent: %s", type(exc).__name__)
            return False
    return send


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Local official date YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="Print messages, send nothing")
    parser.add_argument("--data", default=config.data_dir())
    parser.add_argument("--season", type=int)
    parser.add_argument("--memory", type=Path, default=Path("live_seen.json"),
                        help="Where the job remembers what it has sent today")
    parser.add_argument("--max-hours", type=float, default=5.25,
                        help="Longest time to run before handing over")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    day = date.fromisoformat(args.date)
    data_dir = Path(args.data)
    baselines = expectation.load_season_baselines(args.season or infer_season(day), data_dir)
    memory = Memory(args.memory, day)
    monitor = Monitor(day, memory, baselines, sender(args.dry_run),
                      live_air(baselines.attrs.get("ref_rho"), data_dir))
    outcome = monitor.run(timedelta(hours=args.max_hours))
    print(f"monitor finished: {outcome}; alerts sent today: {sum(memory.sent.values())}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"handoff={'true' if outcome == 'handoff' else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
