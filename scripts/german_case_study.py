"""Did Domingo German's curveball break more in denser air? (2023 season)

Pulls German's 2023 pitches from Statcast, attaches game-time weather from
the nearest airport METAR for every park he pitched in, and fits:

    curveball movement (in) ~ density ratio + spin rate + velocity

Physics predicts Magnus movement scales with air density, so a 1% denser
night should mean roughly 1% more spin-induced break. One pitcher's season is
a small sample: treat the result as a demonstration of the pipeline, then run
the same fit league-wide.

Usage:
    python scripts/german_case_study.py            # writes to outputs/
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pitchwx.ingest.metar import fetch_metars
from pitchwx.ingest.schedule import fetch_schedule
from pitchwx.ingest.statcast import fetch_pitcher
from pitchwx.parks import park_for
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import from_metar

CURVES = {"CU", "KC"}
PERFECT_GAME = pd.Timestamp("2023-06-28")


def find_german() -> int:
    from pybaseball import playerid_lookup

    hits = playerid_lookup("german", "domingo", fuzzy=True)
    hits = hits[hits["name_first"].str.lower() == "domingo"]
    return int(hits.iloc[0]["key_mlbam"])


def with_weather(pitches: pd.DataFrame, season: int) -> pd.DataFrame:
    pitches["game_date"] = pd.to_datetime(pitches["game_date"])
    start, end = pitches["game_date"].min().date(), pitches["game_date"].max().date()
    schedule = fetch_schedule(start, end)

    parts = []
    for home_team, games in pitches.groupby("home_team"):
        park = park_for(home_team, season)
        d0 = games["game_date"].min().date() - timedelta(days=1)
        d1 = games["game_date"].max().date() + timedelta(days=1)
        try:
            metars = fetch_metars(park["station"], d0, d1)
        except (requests.RequestException, ValueError) as exc:  # e.g. a Canadian station
            print(f"  skipping {park['park']}: no METARs from {park['station']} ({exc})")
            continue
        obs = from_metar(metars, park["elevation_ft"], park["station"])
        part = attach_weather(games, schedule, obs, park)
        part["park"] = park["park"]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit(curves: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """OLS with standard errors: movement ~ 1 + density_pct + spin + speed."""
    d = curves.dropna(subset=["movement_in", "density_ratio", "release_spin_rate",
                              "release_speed"])
    X = np.column_stack([
        np.ones(len(d)),
        (d["density_ratio"] - 1.0) * 100.0,  # percent denser than ISA sea level
        d["release_spin_rate"] / 100.0,       # per 100 rpm
        d["release_speed"],
    ])
    y = d["movement_in"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    return beta, se


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2023)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    pid = find_german()
    print(f"Domingo German MLBAM id: {pid}")
    pitches = fetch_pitcher(pid, date(args.season, 3, 1), date(args.season, 11, 30))
    print(f"{len(pitches):,} pitches in {pitches['game_pk'].nunique()} games")

    df = with_weather(pitches, args.season)
    curves = df[df["pitch_type"].isin(CURVES)].copy()
    curves["movement_in"] = np.hypot(curves["pfx_x"], curves["pfx_z"]) * 12.0

    beta, se = fit(curves)
    mean_move = curves["movement_in"].mean()
    print(f"\nCurveballs: {len(curves):,}  mean total break {mean_move:.1f} in")
    print(f"Effect of +1% air density: {beta[1]:+.3f} in (SE {se[1]:.3f})")
    print(f"Physics expectation: about +{mean_move / 100:.3f} in per +1% density")

    games = (curves.groupby(["game_date", "park"])
             .agg(curveballs=("movement_in", "size"),
                  movement_in=("movement_in", "mean"),
                  spin_rpm=("release_spin_rate", "mean"),
                  density_ratio=("density_ratio", "mean"),
                  temp_c=("temp_c", "mean"))
             .reset_index())
    print("\nBy game:")
    print(games.round(3).to_string(index=False))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(games["density_ratio"], games["movement_in"], s=games["curveballs"] * 2,
               alpha=0.6, color="#4a6fa5")
    pg = games[games["game_date"] == PERFECT_GAME]
    if not pg.empty:
        ax.scatter(pg["density_ratio"], pg["movement_in"], s=pg["curveballs"] * 2,
                   color="#c0392b", label="June 28 perfect game")
        ax.legend(frameon=False)
    ax.set_xlabel("Air density vs. sea-level standard (1.00 = 1.225 kg/m³)")
    ax.set_ylabel("Mean curveball break (in)")
    ax.set_title(f"Domingo Germán curveball break by start, {args.season}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / f"german_{args.season}_curveball_density.png", dpi=150)
    print(f"\nChart saved to {args.out}/")


if __name__ == "__main__":
    main()
