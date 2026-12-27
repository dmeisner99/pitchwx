"""Reproduce the white paper's results from your own data pull.

Inputs (all in --data, produced by the Colab pulls; MLB data stays local):
    yankee_stadium_2023_2026_pitches.csv
    tmobile_park_2023_2026_pitches.csv
    german_2023_pitches.csv
    iem_metars_lga_bfi_oak_2023_2026.csv
    game_details.csv

Outputs (in --out):
    slopes_by_park_and_pitch.csv   movement change per 1% density, per park and pitch type
    slopes_pooled.csv              both parks combined (inverse-variance)
    german_curveball_by_start.csv  Germán's curveball movement and air density by start

Usage:
    python scripts/two_park_analysis.py --data data_out --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pitchwx.analysis import (
    PITCH_GROUPS,
    add_deviations,
    clustered_ols,
    filter_pitches,
    inverse_variance_pool,
)
from pitchwx.ingest.gamefeed import parse_roof_closed
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import from_metar

# Statcast home_team -> (METAR station, park elevation in ft, roof handling)
PARKS = {"NYY": ("LGA", 55, "open"), "SEA": ("BFI", 10, "umbrella"), "OAK": ("OAK", 10, "open")}
CONTROLS = ["density_pct", "spin_dev", "velo_dev"]


def with_weather(pitches: pd.DataFrame, team: str, games: pd.DataFrame,
                 metars: pd.DataFrame) -> pd.DataFrame:
    station, elev, roof = PARKS[team]
    g = games[games["game_pk"].isin(pitches["game_pk"])]
    obs = from_metar(metars[metars["station"] == station], elev, station)
    park = pd.Series({"elevation_ft": elev, "cf_bearing_deg": np.nan, "roof": roof})
    out = attach_weather(pitches, g[["game_pk", "start_utc"]], obs, park,
                         games=g[["game_pk", "roof_closed", "cf_bearing_deg"]])
    out["season"] = pd.to_datetime(out["game_date"]).dt.year
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    games = pd.read_csv(args.data / "game_details.csv")
    games["start_utc"] = pd.to_datetime(games["first_pitch_utc"], utc=True)
    games["roof_closed"] = parse_roof_closed(games["roof_closed"])
    metars = pd.read_csv(args.data / "iem_metars_lga_bfi_oak_2023_2026.csv")
    metars["valid"] = pd.to_datetime(metars["valid"], utc=True)

    rows, parks = [], {}
    for team, fname in [("NYY", "yankee_stadium_2023_2026"), ("SEA", "tmobile_park_2023_2026")]:
        raw = pd.read_csv(args.data / f"{fname}_pitches.csv")
        df = add_deviations(filter_pitches(with_weather(raw, team, games, metars)))
        parks[team] = df
        print(f"{team}: {len(df):,} pitches in {df['game_pk'].nunique()} games")
        for name, types in PITCH_GROUPS:
            fit = clustered_ols(df[df["pitch_type"].isin(types)], CONTROLS)
            rows.append({"park": team, "pitch": name, "slope": fit["coef"]["density_pct"],
                         "se": fit["se"]["density_pct"], "pitches": fit["n"],
                         "games": fit["clusters"]})
    slopes = pd.DataFrame(rows)
    slopes.to_csv(args.out / "slopes_by_park_and_pitch.csv", index=False)

    pooled = []
    for name, _ in PITCH_GROUPS:
        s = slopes[slopes["pitch"] == name]
        est, se = inverse_variance_pool(s["slope"], s["se"])
        pooled.append({"pitch": name, "pooled": est, "se": se, "lo95": est - 1.96 * se,
                       "hi95": est + 1.96 * se, "pitches": int(s["pitches"].sum())})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(args.out / "slopes_pooled.csv", index=False)
    print("\nMovement change per +1% air density (physics predicts 1.0):")
    print(pooled.round(2).to_string(index=False))

    # Seattle roof comparison on nights with overlapping air density
    fb = parks["SEA"][parks["SEA"]["pitch_type"].isin({"FF", "SI"})
                      & parks["SEA"]["roof_closed"].notna()].copy()
    fb["roof_closed"] = fb["roof_closed"].astype(bool)
    lo, hi = fb.loc[fb["roof_closed"], "air_density"].quantile([0.1, 0.9])
    m = fb[fb["air_density"].between(lo, hi)]
    by_game = m.groupby(["roof_closed", "game_pk"])["move_pct"].mean()
    sd = by_game.groupby(level=0).agg(["std", "count"])
    f_stat = (sd.loc[False, "std"] / sd.loc[True, "std"]) ** 2
    p = 1 - stats.f.cdf(f_stat, sd.loc[False, "count"] - 1, sd.loc[True, "count"] - 1)
    print(f"\nT-Mobile Park, density {lo:.3f}-{hi:.3f}: game-to-game SD of fastball movement "
          f"{sd.loc[False, 'std']:.2f}% open ({int(sd.loc[False, 'count'])} games) vs "
          f"{sd.loc[True, 'std']:.2f}% closed ({int(sd.loc[True, 'count'])} games); "
          f"F = {f_stat:.2f}, one-sided p = {p:.4f}")

    # Germán's curveball, starts with matched weather (Yankee Stadium and Oakland)
    g = pd.read_csv(args.data / "german_2023_pitches.csv")
    g["home_team"] = g["home_team"].replace({"ATH": "OAK"})  # Statcast relabels Oakland years
    gw = pd.concat([with_weather(g[g["home_team"] == t], t, games, metars) for t in ["NYY", "OAK"]])
    cu = gw[(gw["pitch_type"] == "CU")].dropna(subset=["air_density", "pfx_x", "pfx_z"]).copy()
    cu["movement_in"] = np.hypot(cu["pfx_x"], cu["pfx_z"]) * 12
    by_start = (cu.groupby(["game_date", "home_team"])
                .agg(curveballs=("movement_in", "size"), movement_in=("movement_in", "mean"),
                     spin_rpm=("release_spin_rate", "mean"), air_density=("air_density", "mean"))
                .reset_index())
    by_start.to_csv(args.out / "german_curveball_by_start.csv", index=False)
    print(f"\nGermán curveball: {len(cu)} pitches in {len(by_start)} starts, "
          f"mean spin-induced movement {cu['movement_in'].mean():.1f} in")
    print(by_start.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
