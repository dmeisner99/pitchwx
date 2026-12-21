"""Coors Field check: Rockies pitchers at Coors vs. their own road games.

For each Rockies pitcher, pitch type and season with at least 30 pitches both at
Coors and on the road, movement at Coors is compared with the road average,
adjusting for spin and velocity with coefficients fitted on road games only.
Density for every game uses MLB's game-time temperature and the park's
elevation at standard pressure and 50% humidity; KDEN observations give a
second density estimate at Coors.

Inputs (in --data):
    col_all_2023_2026_pitches.csv     every pitch in Rockies games (Statcast)
    game_details*.csv                 game details incl. venue, elevation, roof, temp
    iem_metars_denver_2023_2026.csv   KDEN METARs

Output (in --out): coors_check.csv

Usage:
    python scripts/coors_check.py --data data_out --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pitchwx.analysis import EXCLUDED_PITCH_TYPES, PITCH_GROUPS, clustered_ols
from pitchwx.ingest.gamefeed import parse_roof_closed
from pitchwx.weather.density import density_from_metar
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import dewpoint_from_rh, from_metar

COORS_ELEV_FT = 5190
KEY = ["pitcher", "pitch_type", "season"]
MIN_PITCHES = 30


def load(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.concat([pd.read_csv(f) for f in sorted(data.glob("game_details*.csv"))])
    games = games.drop_duplicates("game_pk")
    games["start_utc"] = pd.to_datetime(games["first_pitch_utc"], utc=True)
    games["temp_f"] = pd.to_numeric(games["mlb_temp_f"], errors="coerce")
    games["roof_closed"] = parse_roof_closed(games["roof_closed"])

    p = pd.read_csv(data / "col_all_2023_2026_pitches.csv")
    top = p["inning_topbot"].str.lower().eq("top")
    p = p[(top & p["home_team"].eq("COL")) | (~top & p["away_team"].eq("COL"))]  # Rockies pitching
    p = p[~p["pitch_type"].isin(EXCLUDED_PITCH_TYPES) & (p["release_speed"] >= 60)]
    p = p.dropna(subset=["pfx_x", "pfx_z"])
    p = p.merge(games[["game_pk", "venue_name", "venue_elevation_ft", "roof_closed", "temp_f"]],
                on="game_pk")
    open_roof = p["roof_closed"].eq(False).fillna(False).astype(bool)
    p = p[open_roof & p["venue_elevation_ft"].notna() & p["temp_f"].notna()].copy()
    p["season"] = pd.to_datetime(p["game_date"]).dt.year
    p["coors"] = p["venue_name"].eq("Coors Field")
    return p, games


def add_density(p: pd.DataFrame, games: pd.DataFrame, data: Path) -> pd.DataFrame:
    temp_c = (p["temp_f"] - 32) * 5 / 9
    dew_f = dewpoint_from_rh(temp_c, 50) * 9 / 5 + 32
    p["rho"] = density_from_metar(p["temp_f"], dew_f, 29.92, p["venue_elevation_ft"])

    met = pd.read_csv(data / "iem_metars_denver_2023_2026.csv")
    met["valid"] = pd.to_datetime(met["valid"], utc=True)
    obs = from_metar(met[met["station"] == "DEN"], COORS_ELEV_FT, "DEN")
    park = pd.Series({"elevation_ft": COORS_ELEV_FT, "cf_bearing_deg": np.nan, "roof": "open"})
    home = attach_weather(p[p["coors"]], games[["game_pk", "start_utc"]], obs, park)
    home = home[["game_pk", "at_bat_number", "pitch_number", "air_density"]]
    p = p.merge(home.rename(columns={"air_density": "rho_metar"}),
                on=["game_pk", "at_bat_number", "pitch_number"], how="left")
    p["rho_alt"] = np.where(p["coors"], p["rho_metar"], p["rho"])
    return p


def vs_road_baseline(p: pd.DataFrame) -> pd.DataFrame:
    p["move"] = np.hypot(p["pfx_x"], p["pfx_z"]) * 12
    road = p[~p["coors"]]
    base = road.groupby(KEY).agg(base_move=("move", "mean"), base_rho=("rho", "mean"),
                                 base_spin=("release_spin_rate", "mean"),
                                 base_velo=("release_speed", "mean"), n_road=("move", "size"))
    base = base.join(p[p["coors"]].groupby(KEY).size().rename("n_home"), how="inner")
    base = base[(base["n_road"] >= MIN_PITCHES) & (base["n_home"] >= MIN_PITCHES)]
    d = p.merge(base.reset_index(), on=KEY)
    d["move_pct"] = (d["move"] / d["base_move"] - 1) * 100
    d["density_pct"] = (d["rho"] / d["base_rho"] - 1) * 100
    d["density_pct_alt"] = (d["rho_alt"] / d["base_rho"] - 1) * 100
    d["spin_dev"] = (d["release_spin_rate"] - d["base_spin"]) / 100
    d["velo_dev"] = d["release_speed"] - d["base_velo"]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p, games = load(args.data)
    d = vs_road_baseline(add_density(p, games, args.data))
    road_parks = d.loc[~d["coors"], "venue_name"].nunique()
    print(f"{d['pitcher'].nunique()} Rockies pitchers; {d['coors'].sum():,} pitches at Coors, "
          f"{(~d['coors']).sum():,} on the road ({road_parks} venue names; renamed parks "
          "count twice)")

    rows = []
    for name, types in PITCH_GROUPS:
        road = d[~d["coors"] & d["pitch_type"].isin(types)]
        home = d[d["coors"] & d["pitch_type"].isin(types)]
        if len(home) < 300:
            continue
        fit = clustered_ols(road, ["density_pct", "spin_dev", "velo_dev"])
        b = fit["coef"]
        home = home.assign(adj=home["move_pct"] - b["spin_dev"] * home["spin_dev"]
                           - b["velo_dev"] * home["velo_dev"], one=1.0)
        gap = clustered_ols(home, [], y_col="adj")
        rows.append({"pitch": name, "coors_pitches": len(home),
                     "pitchers": home["pitcher"].nunique(),
                     "road_slope": b["density_pct"], "road_slope_se": fit["se"]["density_pct"],
                     "density_gap": home["density_pct"].mean(),
                     "density_gap_kden": home["density_pct_alt"].mean(),
                     "observed_gap": gap["coef"]["const"], "observed_se": gap["se"]["const"],
                     "predicted_by_road_fit": b["const"] + b["density_pct"]
                     * home["density_pct"].mean()})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "coors_check.csv", index=False)
    print(res.round(2).to_string(index=False))
    w = res["coors_pitches"]
    print(f"\nPitch-weighted: density {np.average(res['density_gap'], weights=w):.1f}% "
          f"(KDEN {np.average(res['density_gap_kden'], weights=w):.1f}%), "
          f"movement {np.average(res['observed_gap'], weights=w):.1f}%")


if __name__ == "__main__":
    main()
