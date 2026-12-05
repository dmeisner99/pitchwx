"""Fetch first-pitch time, field orientation and roof state for games in pitch CSVs.

Statcast exports have no clock times. This reads the game_pk values from one
or more pitch CSVs and writes one row per game from the MLB Stats API feed.
It saves only per-game metadata, not per-pitch timestamps, so it stays small.

Usage:
    python scripts/fetch_game_details.py data_out/*_pitches.csv --out data_out/game_details.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from pitchwx.ingest.gamefeed import fetch_feed, game_context


def first_pitch_utc(feed: dict) -> str | None:
    for play in feed.get("liveData", {}).get("plays", {}).get("allPlays", []):
        for ev in play.get("playEvents", []):
            if ev.get("isPitch") and ev.get("startTime"):
                return ev["startTime"]
    return feed.get("gameData", {}).get("datetime", {}).get("dateTime")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data_out/game_details.csv"))
    args = ap.parse_args()

    pks = sorted({int(pk) for f in args.csvs for pk in pd.read_csv(f, usecols=["game_pk"]).game_pk})
    done = pd.read_csv(args.out) if args.out.exists() else pd.DataFrame(columns=["game_pk"])
    todo = [pk for pk in pks if pk not in set(done.game_pk)]
    print(f"{len(pks)} games, {len(todo)} to fetch")

    rows = []
    for i, pk in enumerate(todo, 1):
        try:
            feed = fetch_feed(pk)
        except requests.RequestException as exc:
            print(f"  {pk}: {exc}")
            continue
        ctx = game_context(feed)
        ctx["first_pitch_utc"] = first_pitch_utc(feed)
        rows.append(ctx)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(0.2)

    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} games to {args.out}")


if __name__ == "__main__":
    main()
