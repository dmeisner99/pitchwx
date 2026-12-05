"""Per-reliever weather sensitivity from night-to-night air at the home park.

For Yankees relievers at Yankee Stadium, Mets relievers at Citi Field and
Mariners relievers at T-Mobile Park, each pitch is compared with the same
reliever's average for that pitch type in the same month, and movement is
regressed on air density (controlling for spin and velocity) separately for
each reliever, pitch type and season. A slope of 1.0 matches physics.

Standard errors are calibrated and "relievers differ" is tested by shuffling
each reliever's game-level air density among his games (true effect zero);
then seasons are combined, estimates shrunk toward the pitch-type mean, and
season-to-season stability checked (same steps as reliever_sensitivity.py).

Inputs: as for three_park_analysis.py (in --data).
Outputs (in --out): home_sensitivity_by_season.csv, home_sensitivity.csv,
home_heterogeneity.csv

Usage:
    python scripts/reliever_sensitivity_home.py --data data_out --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import three_park_analysis as tp
from reliever_sensitivity import (
    N_PERMUTATIONS,
    RELIEF_SHARE,
    combine_and_shrink,
    permutation_calibration,
    stability,
)
from scipy import stats

from pitchwx.analysis import PITCH_GROUPS, add_month_deviations, clustered_ols

HOME_TEAM = {"NYY": "NYY", "NYM": "NYM", "SEA": "SEA"}
MIN_MONTH_PITCHES = 10   # relievers throw fewer pitches; the paper's main model uses 20
MIN_GAMES = 10


def home_relievers(df: pd.DataFrame, team: str) -> pd.DataFrame:
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    top = df["inning_topbot"].str.lower().eq("top")
    df = df[top & df["home_team"].eq(team)]          # home team pitching
    starter = df.groupby("game_pk")["pitcher"].first()
    df = df.assign(relief=df["pitcher"] != df["game_pk"].map(starter))
    share = df.groupby(["pitcher", "game_pk"])["relief"].first().groupby("pitcher").mean()
    return df[df["relief"] & df["pitcher"].map(share >= RELIEF_SHARE)]


def home_groups(parks: dict[str, pd.DataFrame]) -> dict:
    group = {t: name for name, types in PITCH_GROUPS for t in types}
    out = {}
    for code, df in parks.items():
        d = add_month_deviations(home_relievers(df, HOME_TEAM[code]), MIN_MONTH_PITCHES)
        d = d.assign(pitch=d["pitch_type"].map(group), park=code)
        for key, s in d[d["pitch"].notna()].groupby(["pitch", "pitcher", "season"]):
            if s["game_pk"].nunique() >= MIN_GAMES:
                out[key] = s
    return out


def density_slope(s: pd.DataFrame) -> tuple[float, float]:
    fit = clustered_ols(s, ["density_pct", "spin_dev", "velo_dev"])
    return fit["coef"]["density_pct"], fit["se"]["density_pct"]


def shuffle_density(s: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    game = s.groupby("game_pk")["density_pct"].mean()
    new = dict(zip(game.index, rng.permutation(game.values), strict=True))
    return s.assign(density_pct=s["density_pct"] - s["game_pk"].map(game) + s["game_pk"].map(new))


def by_season(groups: dict, inflation: dict) -> pd.DataFrame:
    rows = []
    for (pitch, pid, season), s in groups.items():
        est, se = density_slope(s)
        rows.append({"park": s["park"].iloc[0], "pitch": pitch, "pitcher": pid,
                     "name": s["player_name"].iloc[0], "season": season,
                     "games": s["game_pk"].nunique(), "pitches": len(s),
                     "density_sd": s.groupby("game_pk")["density_pct"].mean().std(),
                     "sens": est, "sens_se": se * inflation.get(pitch, 1.0)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    games = tp.load_games(args.data)
    metars = pd.read_csv(args.data / "iem_metars_lga_bfi_oak_2023_2026.csv")
    metars["valid"] = pd.to_datetime(metars["valid"], utc=True)
    parks = {code: tp.with_weather(code, args.data, games, metars) for code in tp.PARKS}

    groups = home_groups(parks)
    perm = permutation_calibration(groups, density_slope, shuffle_density, args.permutations)
    ps = by_season(groups, dict(zip(perm["pitch"], perm["se_inflation"], strict=True)))
    pp, het = combine_and_shrink(ps.rename(columns={"games": "games_coors"}).assign(games_road=0))
    pp = pp.drop(columns=["games_road"]).rename(columns={"games_coors": "games"})
    pp["park"] = pp["pitcher"].map(ps.groupby("pitcher")["park"].first())
    ps.to_csv(args.out / "home_sensitivity_by_season.csv", index=False)
    pp.to_csv(args.out / "home_sensitivity.csv", index=False)
    het = het.merge(perm, on="pitch")
    het.to_csv(args.out / "home_heterogeneity.csv", index=False)

    print(f"{ps['pitcher'].nunique()} relievers, {len(pp)} reliever-pitch combinations; "
          f"median game-to-game density SD {ps['density_sd'].median():.1f}%")
    print(het.round(2).to_string(index=False))
    pairs = stability(ps)
    fastballs = pairs[pairs["pitch"].isin(["Four-seam", "Sinker"])]
    for label, sub in [("all pitch types", pairs), ("four-seams and sinkers", fastballs)]:
        if len(sub) > 2:
            r, pv = stats.pearsonr(sub["dev"], sub["dev_next"])
            print(f"Season-to-season repeat, {label}: r = {r:.2f}, p = {pv:.3f}, {len(sub)} pairs")
    print(f"Median per-season standard error: {np.median(ps['sens_se']):.2f}")


if __name__ == "__main__":
    main()
