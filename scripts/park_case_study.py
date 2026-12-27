"""Park case study: does pitch movement track air density at one ballpark?

For every pitch thrown at the park (both teams), compare each pitch's
movement to that pitcher's own average for that pitch type at that park in
that season, then regress the percentage difference on the percentage
difference in air density. Physics predicts a slope near 1.0: 1% denser
air, 1% more spin-induced movement.

Seattle (T-Mobile Park) adds a natural experiment: its roof covers but does
not enclose the park, so the air is the same with the roof open or closed
while field-level wind is blocked when it's closed.

Usage:
    python scripts/park_case_study.py --team NYY --seasons 2023 2024 2025
    python scripts/park_case_study.py --team SEA --seasons 2023 2024 2025
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pitchwx.ingest.gamefeed import (
    fetch_feed,
    game_context,
    pitch_times,
    roof_closed_flag,
)
from pitchwx.ingest.metar import fetch_metars
from pitchwx.ingest.schedule import fetch_schedule
from pitchwx.ingest.statcast import COLUMNS
from pitchwx.parks import park_for
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import from_metar

GROUPS = {
    "Fastballs (FF, SI, FC)": {"FF", "SI", "FC"},
    "Breaking balls (CU, KC, SL, ST, SV)": {"CU", "KC", "SL", "ST", "SV"},
    "Offspeed (CH, FS)": {"CH", "FS"},
}


def season_pitches(team: str, season: int, cache: Path) -> pd.DataFrame:
    path = cache / f"statcast_home_{team}_{season}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from pybaseball import cache as pb_cache
    from pybaseball import statcast

    pb_cache.enable()
    df = statcast(f"{season}-03-15", f"{season}-11-15", team=team)
    df = df[(df["home_team"] == team) & (df["game_type"] == "R")]
    df = df[[c for c in COLUMNS if c in df.columns]]
    cache.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def season_weather(team: str, season: int, cache: Path) -> pd.DataFrame:
    park = park_for(team, season)
    pitches = season_pitches(team, season, cache)
    pitches["game_date"] = pd.to_datetime(pitches["game_date"])
    d0, d1 = pitches["game_date"].min().date(), pitches["game_date"].max().date()

    schedule = fetch_schedule(d0, d1)
    feeds = [fetch_feed(int(pk)) for pk in pitches["game_pk"].unique()]
    games = pd.DataFrame([game_context(f) for f in feeds])
    times = pd.concat([pitch_times(f) for f in feeds], ignore_index=True)

    metars = fetch_metars(park["station"], d0, date(d1.year, d1.month, d1.day))
    obs = from_metar(metars, park["elevation_ft"], park["station"])
    out = attach_weather(pitches, schedule, obs, park, exact_times=times, games=games)
    out["season"] = season
    return out


def add_deviations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["movement_in"] = np.hypot(df["pfx_x"], df["pfx_z"]) * 12.0
    keys = ["pitcher", "pitch_type", "season"]
    g = df.groupby(keys)
    df["move_pct"] = (df["movement_in"] / g["movement_in"].transform("mean") - 1) * 100
    df["spin_dev"] = (df["release_spin_rate"] - g["release_spin_rate"].transform("mean")) / 100
    df["velo_dev"] = df["release_speed"] - g["release_speed"].transform("mean")
    rho_mean = df.groupby("season")["air_density"].transform("mean")
    df["density_pct"] = (df["air_density"] / rho_mean - 1) * 100
    return df


def ols(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    d = df.dropna(subset=["move_pct", *cols])
    X = np.column_stack([np.ones(len(d)), *[d[c].to_numpy() for c in cols]])
    y = d["move_pct"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    return beta, se, len(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True, help="Statcast home_team code, e.g. NYY, NYM, SEA")
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    df = pd.concat([season_weather(args.team, s, args.cache) for s in args.seasons],
                   ignore_index=True)
    df = add_deviations(df.dropna(subset=["air_density", "pfx_x", "pfx_z"]))
    park = park_for(args.team, args.seasons[-1])["park"]
    print(f"\n{park}: {len(df):,} pitches, {df['game_pk'].nunique()} games, "
          f"density range {df['air_density'].min():.3f}-{df['air_density'].max():.3f} kg/m^3")

    cols = ["density_pct", "spin_dev", "velo_dev"]
    if df["wind_pitch_axis_mph"].notna().mean() > 0.5:
        cols.append("wind_pitch_axis_mph")
    print("\nMovement change per +1% air density (physics predicts about +1.0%):")
    for name, types in GROUPS.items():
        beta, se, n = ols(df[df["pitch_type"].isin(types)], cols)
        print(f"  {name:38s} {beta[1]:+.2f}% (SE {se[1]:.2f}), n={n:,}")

    roof_closed = roof_closed_flag(df["roof_closed"])  # unknown falls back to outdoor
    if roof_closed.any():
        print("\nRoof open vs. closed (same outside air; closed blocks the wind):")
        for state, part in df.groupby(roof_closed):
            beta, se, n = ols(part, ["density_pct", "spin_dev", "velo_dev"])
            label = "closed" if state else "open"
            print(f"  roof {label:6s} density slope {beta[1]:+.2f}% (SE {se[1]:.2f}), "
                  f"games={part['game_pk'].nunique()}, residual SD "
                  f"{part['move_pct'].std():.2f}%")

    by_game = (df.groupby(["game_pk", "game_date"])
               .agg(density_pct=("density_pct", "mean"), move_pct=("move_pct", "mean"),
                    temp_c=("temp_c", "mean"), roof_closed=("roof_closed", "first"),
                    pitches=("move_pct", "size"))
               .reset_index())

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(0, color="#bbb", lw=0.8)
    ax.axvline(0, color="#bbb", lw=0.8)
    lim = np.nanmax(np.abs(by_game["density_pct"])) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="#999", ls="--", lw=1, label="Physics: 1 to 1")
    closed = roof_closed_flag(by_game["roof_closed"])
    ax.scatter(by_game.loc[~closed, "density_pct"], by_game.loc[~closed, "move_pct"],
               s=12, color="#4a6fa5", alpha=0.7, label="Game")
    if closed.any():
        ax.scatter(by_game.loc[closed, "density_pct"], by_game.loc[closed, "move_pct"],
                   s=12, color="#c0392b", alpha=0.7, label="Roof closed")
    ax.set_xlabel("Air density vs. park-season average (%)")
    ax.set_ylabel("Pitch movement vs. pitcher's average (%)")
    ax.set_title(f"{park}: movement vs. air density, by game")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / f"{args.team}_movement_vs_density.png", dpi=150)
    print(f"\nChart saved to {args.out}/")


if __name__ == "__main__":
    main()
