"""Check the live-alert rules against MLB: do hitters do better once a rule is met?

For every plate appearance, takes the pitcher's main fastball (four-seam or sinker) before
it: his last five, his first eight that day, and his average in his other games that season.
Then compares wOBA when a rule in pitchwx.lidom.alerts is met with when it is not, for the
same pitcher and season, holding pitch count, times through the order, platoon side and the
batter's season wOBA fixed. Standard errors are clustered by game.

    python scripts/live_rule_check.py --data DIR --years 2022 2023 2024 2025 2026

DIR/<year>/statcast_<year>_pitches.parquet comes from the Colab pulls and stays local.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pitchwx.lidom.alerts import (
    FADING_MPH,
    FASTBALLS,
    FIRST,
    FLAT_IN,
    LIGHT_MPH,
    WINDOW,
    same_pitch,
)

COLUMNS = ["game_pk", "at_bat_number", "pitch_number", "pitcher", "batter", "p_throws", "stand",
           "pitch_type", "release_speed", "pfx_x", "pfx_z", "woba_value", "woba_denom"]
GAME = ["game_pk", "pitcher"]
ORDER = ["game_pk", "at_bat_number", "pitch_number"]


def plate_appearances(pitches: pd.DataFrame, year: int) -> pd.DataFrame:
    """One row per plate appearance with the pitcher's fastball state just before it."""
    p = pitches.sort_values(ORDER, kind="stable").copy()
    p["movement"] = np.hypot(p["pfx_x"], p["pfx_z"]) * 12
    p["pitch_count"] = p.groupby(GAME).cumcount()
    fast = p[p["pitch_type"].isin(FASTBALLS) & p["release_speed"].notna() & p["movement"].notna()]
    main = (fast.groupby(["pitcher", "pitch_type"]).size().reset_index(name="n")
            .sort_values("n").drop_duplicates("pitcher", keep="last"))
    fast = fast.merge(main[["pitcher", "pitch_type"]], on=["pitcher", "pitch_type"])
    fast = fast.sort_values(ORDER, kind="stable")
    fast = fast[fast.groupby(GAME)["release_speed"].transform(same_pitch).astype(bool)]
    by_game = fast.groupby(GAME)
    fast["i"] = by_game.cumcount()
    for column, name in (("release_speed", "mph"), ("movement", "inches")):
        fast[f"now_{name}"] = by_game[column].transform(lambda s: s.rolling(WINDOW).mean())
    first = fast[fast["i"] < FIRST].groupby(GAME)["release_speed"].mean().rename("start_mph")
    game = by_game.agg(mph=("release_speed", "sum"), inches=("movement", "sum"),
                       n=("movement", "size")).reset_index()
    total = game.groupby("pitcher")[["mph", "inches", "n"]].transform("sum")
    others = total["n"] - game["n"]
    for name in ("mph", "inches"):
        game[f"season_{name}"] = ((total[name] - game[name]) / others).where(others >= 50)
    state = fast.drop_duplicates(["game_pk", "pitcher", "at_bat_number"], keep="last")
    state = state[[*GAME, "at_bat_number", "i", "now_mph", "now_inches"]]
    start = p.drop_duplicates(["game_pk", "at_bat_number"])[
        ["game_pk", "at_bat_number", "pitch_count"]]
    pa = p[p["woba_denom"].eq(1)].drop(columns="pitch_count").merge(
        start, on=["game_pk", "at_bat_number"])
    pa["before"] = pa["at_bat_number"] - 1
    pa = pd.merge_asof(pa.sort_values("before"),
                       state.rename(columns={"at_bat_number": "before"}).sort_values("before"),
                       on="before", by=GAME)
    pa = pa.merge(first, on=GAME, how="left").merge(
        game[[*GAME, "season_mph", "season_inches"]], on=GAME, how="left")
    pa = pa.sort_values(["game_pk", "at_bat_number"])
    pa["faced"] = pa.groupby(GAME).cumcount()
    batter = pa.groupby("batter")["woba_value"].agg(["sum", "size"])
    pa["batter_woba"] = ((pa["batter"].map(batter["sum"]) - pa["woba_value"] + 32.0)
                         / (pa["batter"].map(batter["size"]) - 1 + 100))
    return pa.assign(year=year)


def cost(pa: pd.DataFrame, rule: str) -> tuple[float, float, int]:
    """wOBA points hitters gain when a rule is met, its standard error and cases."""
    x = pa.copy()
    x["same_side"] = (x["stand"] == x["p_throws"]).astype(float)
    bins = np.clip(x["pitch_count"] // 12, 0, 9)
    for k in range(1, 10):
        x[f"pc{k}"] = (bins == k).astype(float)
    x["second"] = x["faced"].between(9, 17).astype(float)
    x["third"] = (x["faced"] >= 18).astype(float)
    terms = [rule, "same_side", "batter_woba", *[f"pc{k}" for k in range(1, 10)],
             "second", "third"]
    x["points"] = x["woba_value"].astype(float) * 1000
    keys = x["pitcher"].astype(str) + "-" + x["year"].astype(str)
    data = x[["points", *terms]].astype(float)
    data = data - data.groupby(keys).transform("mean")
    design, outcome = data[terms].to_numpy(), data["points"].to_numpy()
    inverse = np.linalg.pinv(design.T @ design)
    beta = inverse @ design.T @ outcome
    scores = pd.DataFrame(design * (outcome - design @ beta)[:, None])
    scores = scores.groupby(x["game_pk"].to_numpy()).sum().to_numpy()
    variance = inverse @ (scores.T @ scores) @ inverse
    return float(beta[0]), float(np.sqrt(variance[0, 0])), int(x[rule].sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    args = parser.parse_args()
    pa = pd.concat([
        plate_appearances(pd.read_parquet(
            args.data / str(year) / f"statcast_{year}_pitches.parquet", columns=COLUMNS), year)
        for year in args.years], ignore_index=True)
    print(f"plate appearances: {len(pa):,}")
    season = pa[(pa["i"] >= WINDOW - 1) & pa["season_mph"].notna()].copy()
    today = pa[(pa["i"] >= FIRST + WINDOW - 1) & pa["start_mph"].notna()].copy()
    season["light"] = (season["now_mph"] <= season["season_mph"] - LIGHT_MPH).astype(float)
    season["flat"] = (season["now_inches"] <= season["season_inches"] - FLAT_IN).astype(float)
    today["fading"] = (today["now_mph"] <= today["start_mph"] - FADING_MPH).astype(float)
    for rule, frame in (("light", season), ("fading", today), ("flat", season)):
        points, error, cases = cost(frame, rule)
        print(f"{rule:7s} {points:+6.1f} wOBA points, SE {error:.1f} ({cases:,} of {len(frame):,})")


if __name__ == "__main__":
    main()
