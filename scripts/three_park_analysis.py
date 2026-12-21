"""Three-park results in the white paper: Yankee Stadium, Citi Field and T-Mobile Park.

Each pitch is compared with the same pitcher's average for that pitch type in the
same month (the paper's main model). Full-season baselines are reported alongside
for comparison.

Inputs (all in --data, produced by the Colab pulls; MLB data stays local):
    yankee_stadium_2023_2026_pitches.csv
    citi_field_2023_2026_pitches.csv
    tmobile_park_2023_2026_pitches.csv
    iem_metars_lga_bfi_oak_2023_2026.csv
    game_details*.csv            one or more game-detail files (combined, deduplicated)

Outputs (in --out):
    slopes_month_by_park.csv     movement change per 1% density, same-month baselines
    slopes_month_pooled.csv      three parks combined (inverse-variance)
    slopes_season_pooled.csv     the same with full-season baselines
    roof_comparison.txt          Seattle roof-open vs roof-closed scatter test
    outcomes_month.csv           whiff, CSW and run value per 1% density

Usage:
    python scripts/three_park_analysis.py --data data_out --out outputs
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
    add_month_deviations,
    add_outcomes,
    clustered_ols,
    filter_pitches,
    inverse_variance_pool,
)
from pitchwx.ingest.gamefeed import parse_roof_closed
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import from_metar

# park code -> (pitch file stem, venue name, METAR station, elevation ft, roof handling)
PARKS = {
    "NYY": ("yankee_stadium_2023_2026", "Yankee Stadium", "LGA", 55, "open"),
    "NYM": ("citi_field_2023_2026", "Citi Field", "LGA", 10, "open"),
    "SEA": ("tmobile_park_2023_2026", "T-Mobile Park", "BFI", 10, "umbrella"),
}
CONTROLS = ["density_pct", "spin_dev", "velo_dev"]
OUTCOME_GROUPS = [("Fastballs", {"FF", "SI", "FC"}),
                  ("Breaking balls", {"SL", "ST", "CU", "KC", "SV"}),
                  ("Offspeed", {"CH", "FS"})]
OUTCOMES = [("whiff", "Whiff % per swing"), ("csw", "Called + swinging strike %"),
            ("rv", "Run value per 100 pitches")]


def load_games(data: Path) -> pd.DataFrame:
    games = pd.concat([pd.read_csv(f) for f in sorted(data.glob("game_details*.csv"))])
    games = games.drop_duplicates("game_pk")
    games["start_utc"] = pd.to_datetime(games["first_pitch_utc"], utc=True)
    games["roof_closed"] = parse_roof_closed(games["roof_closed"])
    return games


def with_weather(code: str, data: Path, games: pd.DataFrame, metars: pd.DataFrame) -> pd.DataFrame:
    stem, venue, station, elev, roof = PARKS[code]
    pitches = pd.read_csv(data / f"{stem}_pitches.csv")
    g = games[games["game_pk"].isin(pitches["game_pk"]) & games["venue_name"].eq(venue)]
    pitches = pitches[pitches["game_pk"].isin(g["game_pk"])]
    obs = from_metar(metars[metars["station"] == station], elev, station)
    park = pd.Series({"elevation_ft": elev, "cf_bearing_deg": np.nan, "roof": roof})
    out = attach_weather(pitches, g[["game_pk", "start_utc"]], obs, park,
                         games=g[["game_pk", "roof_closed", "cf_bearing_deg"]])
    out["season"] = pd.to_datetime(out["game_date"]).dt.year
    out["park"] = code
    return filter_pitches(out)


def slopes(parks: dict[str, pd.DataFrame], prep) -> pd.DataFrame:
    rows = []
    for code, df in parks.items():
        d = prep(df)
        for name, types in PITCH_GROUPS:
            fit = clustered_ols(d[d["pitch_type"].isin(types)], CONTROLS)
            rows.append({"park": code, "pitch": name, "slope": fit["coef"]["density_pct"],
                         "se": fit["se"]["density_pct"], "pitches": fit["n"],
                         "games": fit["clusters"]})
    return pd.DataFrame(rows)


def pooled(by_park: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, _ in PITCH_GROUPS:
        s = by_park[by_park["pitch"] == name]
        est, se = inverse_variance_pool(list(s["slope"]), list(s["se"]))
        rows.append({"pitch": name, "slope": est, "se": se, "lo95": est - 1.96 * se,
                     "hi95": est + 1.96 * se, "pitches": int(s["pitches"].sum())})
    return pd.DataFrame(rows)


def roof_comparison(sea: pd.DataFrame) -> str:
    """Game-to-game SD of fastball movement, roof open vs closed, on overlapping-density nights."""
    lines = []
    month = add_month_deviations(sea)
    season = add_deviations(sea)
    for label, d in [("same-month baselines", month), ("full-season baselines", season)]:
        fb = d[d["pitch_type"].isin({"FF", "SI"}) & d["roof_closed"].notna()].copy()
        fb["roof_closed"] = fb["roof_closed"].astype(bool)
        lo, hi = fb.loc[fb["roof_closed"], "air_density"].quantile([0.1, 0.9])
        m = fb[fb["air_density"].between(lo, hi)]
        games = m.groupby(["roof_closed", "game_pk"])["move_pct"].mean()
        opened, closed = games.loc[False], games.loc[True]
        f = (opened.std() / closed.std()) ** 2
        p = 1 - stats.f.cdf(f, len(opened) - 1, len(closed) - 1)
        lev = stats.levene(opened, closed, center="median").pvalue
        lines.append(f"{label}: density {lo:.3f}-{hi:.3f} kg/m3; open SD {opened.std():.2f}% "
                     f"({len(opened)} games), closed SD {closed.std():.2f}% ({len(closed)} games); "
                     f"F = {f:.2f}, p = {p:.2f}; Levene p = {lev:.2f}")
    return "\n".join(lines)


def outcomes(parks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = add_outcomes(pd.concat(parks.values(), ignore_index=True))
    a["month"] = pd.to_datetime(a["game_date"]).dt.month
    g = a.groupby(["pitcher", "pitch_type", "season", "month", "park"])
    a["density_pct"] = (a["air_density"] / g["air_density"].transform("mean") - 1) * 100
    for c, _ in OUTCOMES:
        a[c + "_dev"] = a[c] - g[c].transform("mean")
    a["gid"] = a["park"] + "_" + a["game_pk"].astype(str)
    rows = []
    for group, types in OUTCOME_GROUPS:
        d = a[a["pitch_type"].isin(types)]
        for c, label in OUTCOMES:
            fit = clustered_ols(d, ["density_pct"], y_col=c + "_dev", cluster="gid")
            rows.append({"group": group, "outcome": label, "per_1pct": fit["coef"]["density_pct"],
                         "se": fit["se"]["density_pct"], "n": fit["n"],
                         "mean": d[c].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    games = load_games(args.data)
    metars = pd.read_csv(args.data / "iem_metars_lga_bfi_oak_2023_2026.csv")
    metars["valid"] = pd.to_datetime(metars["valid"], utc=True)
    parks = {code: with_weather(code, args.data, games, metars) for code in PARKS}
    for code, df in parks.items():
        print(f"{code}: {len(df):,} pitches in {df['game_pk'].nunique()} games")

    month = slopes(parks, add_month_deviations)
    month.to_csv(args.out / "slopes_month_by_park.csv", index=False)
    month_pool = pooled(month)
    month_pool.to_csv(args.out / "slopes_month_pooled.csv", index=False)
    season_pool = pooled(slopes(parks, add_deviations))
    season_pool.to_csv(args.out / "slopes_season_pooled.csv", index=False)
    print("\nSame-month baselines, by park:")
    print(month.pivot(index="pitch", columns="park", values="slope").round(2).to_string())
    print("\nThree parks combined (same-month | full-season):")
    both = month_pool[["pitch", "slope", "se"]].merge(
        season_pool[["pitch", "slope", "se"]], on="pitch", suffixes=("_month", "_season"))
    print(both.round(2).to_string(index=False))

    roof = roof_comparison(parks["SEA"])
    (args.out / "roof_comparison.txt").write_text(roof + "\n")
    print("\nSeattle roof comparison:\n" + roof)

    res = outcomes(parks)
    res.to_csv(args.out / "outcomes_month.csv", index=False)
    print("\nOutcomes per 1% denser air (same-month baselines):")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
