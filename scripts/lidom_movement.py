"""Estimate how much LIDOM pitch movement changes with air density.

Uses the same within pitcher x pitch-type fixed-effects model and game-clustered
errors as scripts/movement_channel.py, on backfilled LIDOM pitches and games.

Usage:
    export PITCHWX_DATA_DIR=~/pitchwx_data_private
    python scripts/lidom_movement.py --season 2026
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pitchwx.fixed_effects import fit
from pitchwx.lidom import config
from pitchwx.weather.density import density_from_metar

MLB_MOVEMENT_COEF = 1.00
MLB_MOVEMENT_SE = 0.02

# Same pitch-type groups as scripts/movement_channel.py.
PITCH_GROUPS = {
    "FF": "Four-seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider",
    "ST": "Sweeper", "SV": "Sweeper", "CU": "Curveball", "KC": "Curveball",
    "CS": "Curveball", "CH": "Changeup", "FS": "Splitter", "FO": "Splitter",
}


def load_season(season: int, data_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read backfilled pitches and per-segment game air rows for a season."""
    data_dir = Path(data_dir)
    pitches_path = data_dir / f"lidom_pitches_{season}.parquet"
    air_path = data_dir / f"lidom_game_air_{season}.parquet"
    games_path = data_dir / f"lidom_games_{season}.parquet"
    if not pitches_path.exists():
        raise SystemExit(f"Missing {pitches_path}; run scripts/lidom_backfill.py first")
    if not air_path.exists():
        if games_path.exists():
            # Backward compatibility with earlier one-row-per-game files.
            games = pd.read_parquet(games_path)
            games["air_segment"] = 0
            return pd.read_parquet(pitches_path), games
        raise SystemExit(f"Missing {air_path}; run scripts/lidom_backfill.py first")
    return pd.read_parquet(pitches_path), pd.read_parquet(air_path)


def prepare_games(games: pd.DataFrame) -> pd.DataFrame:
    """Add temperature and pressure parts of dair_pct for each game."""
    g = games.copy()
    if "venue_id" not in g.columns:
        g["venue_id"] = "all"
    numeric = [
        "rho", "dair_pct", "temp_f", "dewpoint_f", "altimeter_inhg", "elevation_ft",
    ]
    for col in numeric:
        if col in g.columns:
            g[col] = pd.to_numeric(g[col], errors="coerce")
    if "dair_pct" not in g.columns:
        if "rho" in g.columns and "venue_id" in g.columns:
            mean_rho = g.groupby("venue_id")["rho"].transform("mean")
            g["dair_pct"] = (g["rho"] / mean_rho - 1.0) * 100.0
        else:
            g["dair_pct"] = np.nan
    for col in ("rho", "temp_f", "dewpoint_f", "altimeter_inhg", "elevation_ft"):
        if col not in g.columns:
            g[col] = np.nan

    g["d_temp"] = np.nan
    g["d_press"] = np.nan
    required = ["rho", "dair_pct", "temp_f", "dewpoint_f", "altimeter_inhg", "elevation_ft"]
    valid = g[required].notna().all(axis=1)
    if not valid.any():
        return g

    work = g.loc[valid].copy()
    work["state"] = work["venue_id"].astype(str)
    ref = work.groupby("state")[["temp_f", "dewpoint_f", "altimeter_inhg"]].transform("mean")
    dew_ref = np.minimum(ref["dewpoint_f"], work["temp_f"])
    rho_t = density_from_metar(
        work["temp_f"], dew_ref, ref["altimeter_inhg"], work["elevation_ft"]
    )
    rho_ref = density_from_metar(
        ref["temp_f"], ref["dewpoint_f"], ref["altimeter_inhg"], work["elevation_ft"]
    )
    d_temp = pd.Series((rho_t / rho_ref - 1.0) * 100.0, index=work.index)
    d_temp = d_temp - d_temp.groupby(work["state"]).transform("mean")
    rho_mean = work.groupby("state")["rho"].transform("mean")
    dair_calc = (work["rho"] / rho_mean - 1.0) * 100.0
    g.loc[work.index, "d_temp"] = d_temp
    g.loc[work.index, "d_press"] = dair_calc - d_temp
    return g


def build_sample(
    pitches_df: pd.DataFrame,
    games_df: pd.DataFrame,
    min_pitches: int = 25,
) -> tuple[pd.DataFrame, list[str]]:
    """Mount the analysis sample and count-dummy controls."""
    if pitches_df is None or pitches_df.empty:
        return pd.DataFrame(), []
    p = pitches_df.copy()
    for col in ("movement_in", "start_speed"):
        if col in p.columns:
            p[col] = pd.to_numeric(p[col], errors="coerce")
        else:
            p[col] = np.nan
    if "pitch_type" not in p.columns:
        return pd.DataFrame(), []
    p["ptype"] = p["pitch_type"].map(PITCH_GROUPS)
    p = p[p["ptype"].notna()].copy()

    g = prepare_games(games_df)
    keep = ["game_pk", "air_segment", "dair_pct", "d_temp", "d_press"]
    for col in keep:
        if col not in g.columns:
            g[col] = 0 if col == "air_segment" else np.nan
    if "air_segment" not in p.columns:
        p["air_segment"] = 0
    p["air_segment"] = pd.to_numeric(p["air_segment"], errors="coerce").fillna(0).astype(int)
    g["air_segment"] = pd.to_numeric(g["air_segment"], errors="coerce").fillna(0).astype(int)
    p = p.merge(
        g[keep].drop_duplicates(["game_pk", "air_segment"]),
        on=["game_pk", "air_segment"], how="left",
    )
    p = p[p["movement_in"] > 1.0]
    p = p[p["dair_pct"].notna()]
    if p.empty:
        return p, []

    if {"balls", "strikes"} <= set(p.columns):
        balls = pd.to_numeric(p["balls"], errors="coerce")
        strikes = pd.to_numeric(p["strikes"], errors="coerce")
        p = p[~((balls > 3) | (strikes > 2))].copy()
        if p.empty:
            return p, []

    group_size = p.groupby(["pitcher_id", "ptype"])["ptype"].transform("size")
    p = p[group_size >= min_pitches].copy()
    if p.empty:
        return p, []

    p["log_move"] = 100.0 * np.log(p["movement_in"].astype(float))
    p["fe"] = p.groupby(["pitcher_id", "ptype"], sort=False).ngroup()
    p["same_side"] = p["stand"].eq(p["p_throws"]).astype(float)

    controls = ["same_side"]
    if {"balls", "strikes"} <= set(p.columns):
        count_label = (
            p["balls"].fillna(-1).astype(int).astype(str) + "-"
            + p["strikes"].fillna(-1).astype(int).astype(str)
        )
        dummies = pd.get_dummies(count_label, prefix="c", drop_first=True, dtype=float)
        if len(dummies.columns):
            p = pd.concat([p, dummies], axis=1)
            controls += list(dummies.columns)
    return p, controls


def within_park_sd(games_df: pd.DataFrame) -> tuple[float, pd.Series]:
    """Pooled SD of dair_pct within parks and per-park SDs."""
    if games_df is None or games_df.empty or "dair_pct" not in games_df.columns:
        return float("nan"), pd.Series(dtype=float)
    g = games_df.copy()
    if "venue_id" not in g.columns:
        g["venue_id"] = "all"
    g["dair_pct"] = pd.to_numeric(g["dair_pct"], errors="coerce")
    subset = ["game_pk", "air_segment"] if "air_segment" in g.columns else ["game_pk"]
    g = g[g["dair_pct"].notna()].drop_duplicates(subset)
    if g.empty:
        return float("nan"), pd.Series(dtype=float)
    per_park = g.groupby("venue_id")["dair_pct"].std()
    within = g["dair_pct"] - g.groupby("venue_id")["dair_pct"].transform("mean")
    return float(within.std()), per_park


def analyze(season: int, data_dir: Path | str, min_pitches: int = 25) -> dict[str, Any]:
    """Run the LIDOM movement regression and return the estimates."""
    pitches_df, games_df = load_season(season, data_dir)
    sample, controls = build_sample(pitches_df, games_df, min_pitches=min_pitches)
    if sample.empty:
        raise SystemExit(
            f"No LIDOM pitches matched the movement sample for season {season} "
            f"(min {min_pitches} pitches per pitcher x pitch type)"
        )

    mov = fit(sample, "log_move", ["dair_pct"], controls, "fe").iloc[0]
    vel = None
    if sample["start_speed"].notna().any():
        vfit = fit(sample, "start_speed", ["dair_pct"], controls, "fe").iloc[0]
        if int(vfit["n"]) > 0:
            vel = vfit

    tp = None
    tp_vel = None
    if sample[["d_temp", "d_press"]].notna().all(axis=1).any():
        tfit = fit(sample, "log_move", ["d_temp", "d_press"], controls, "fe")
        if int(tfit["n"].iloc[0]) > 0:
            tp = tfit.set_index("term")
        if sample["start_speed"].notna().any():
            vtf = fit(sample, "start_speed", ["d_temp", "d_press"], controls, "fe")
            if int(vtf["n"].iloc[0]) > 0:
                tp_vel = vtf.set_index("term")

    sd, per_park = within_park_sd(games_df)
    results: dict[str, Any] = {
        "season": season,
        "coef": float(mov["coef"]),
        "se": float(mov["se"]),
        "n_pitches": int(mov["n"]),
        "n_games": int(sample["game_pk"].nunique()),
        "n_pitchers": int(sample["pitcher_id"].nunique()),
        "n_groups": int(sample["fe"].nunique()),
        "sd_dair_pct_within_parks": sd,
        "sd_by_park": per_park.to_dict(),
        "velocity_coef": float(vel["coef"]) if vel is not None else None,
        "velocity_se": float(vel["se"]) if vel is not None else None,
        "velocity_n": int(vel["n"]) if vel is not None else 0,
    }
    if tp is not None:
        results.update({
            "d_temp_coef": float(tp.loc["d_temp", "coef"]),
            "d_temp_se": float(tp.loc["d_temp", "se"]),
            "d_press_coef": float(tp.loc["d_press", "coef"]),
            "d_press_se": float(tp.loc["d_press", "se"]),
            "temp_press_n": int(tp["n"].iloc[0]),
        })
    else:
        results.update({
            "d_temp_coef": None, "d_temp_se": None,
            "d_press_coef": None, "d_press_se": None, "temp_press_n": 0,
        })
    if tp_vel is not None:
        results.update({
            "velocity_d_temp_coef": float(tp_vel.loc["d_temp", "coef"]),
            "velocity_d_temp_se": float(tp_vel.loc["d_temp", "se"]),
            "velocity_d_press_coef": float(tp_vel.loc["d_press", "coef"]),
            "velocity_d_press_se": float(tp_vel.loc["d_press", "se"]),
        })
    return results


def format_report(results: dict[str, Any]) -> str:
    """Format the movement comparison table and notes."""
    coef = results["coef"]
    se = results["se"]
    lo, hi = coef - 1.96 * se, coef + 1.96 * se
    lines = [
        f"LIDOM {results['season']} movement test: {results['n_pitches']:,} pitches, "
        f"{results['n_games']:,} games, {results['n_pitchers']:,} pitchers, "
        f"{results['n_groups']:,} pitcher x pitch-type groups",
        f"Movement per 1% denser air: {coef:+.3f} +/- {se:.3f} (SE; 95% CI "
        f"{lo:+.3f} to {hi:+.3f}) | MLB 2022-2026: "
        f"{MLB_MOVEMENT_COEF:+.2f} +/- {MLB_MOVEMENT_SE:.2f}",
    ]
    if results.get("velocity_coef") is not None:
        lines.append(
            f"Velocity per 1% denser air: {results['velocity_coef']:+.3f} "
            f"+/- {results['velocity_se']:.3f} mph (n={results['velocity_n']:,})"
        )
    if results.get("d_temp_coef") is not None:
        lines.append(
            f"Movement temperature part: {results['d_temp_coef']:+.3f} "
            f"+/- {results['d_temp_se']:.3f}; pressure part: "
            f"{results['d_press_coef']:+.3f} +/- {results['d_press_se']:.3f} "
            f"(n={results['temp_press_n']:,})"
        )
    if results.get("velocity_d_temp_coef") is not None:
        lines.append(
            f"Velocity temperature part: {results['velocity_d_temp_coef']:+.3f} "
            f"+/- {results['velocity_d_temp_se']:.3f} mph; pressure part: "
            f"{results['velocity_d_press_coef']:+.3f} "
            f"+/- {results['velocity_d_press_se']:.3f} mph"
        )
    sd = results.get("sd_dair_pct_within_parks")
    if sd is not None and np.isfinite(sd):
        lines.append(f"SD of dair_pct within parks: {sd:.2f}%")
        if results.get("sd_by_park"):
            park_text = ", ".join(
                f"{int(venue_id)}: {value:.2f}%"
                for venue_id, value in results["sd_by_park"].items()
                if value is not None and np.isfinite(value)
            )
            if park_text:
                lines.append(f"  by park: {park_text}")
    if 1.96 * se > 0.5:
        lines.append(
            "Note: the 95% interval is wider than +/- 0.5; LIDOM's day-to-day air "
            "varies little, so this estimate may be imprecise."
        )
    return "\n".join(lines)


def run_movement(
    season: int, data_dir: Path | str | None = None, min_pitches: int = 25
) -> tuple[dict[str, Any], str]:
    """Analyze, print the report and write lidom_movement_<season>.txt."""
    data_path = Path(data_dir if data_dir is not None else config.data_dir())
    results = analyze(season, data_path, min_pitches=min_pitches)
    text = format_report(results)
    (data_path / f"lidom_movement_{season}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return results, text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LIDOM movement vs air density test")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--data", type=Path, default=None,
                        help="Data dir (default PITCHWX_DATA_DIR or ./data_private)")
    parser.add_argument("--min-pitches", type=int, default=25)
    args = parser.parse_args(argv)
    run_movement(args.season, args.data, min_pitches=args.min_pitches)


if __name__ == "__main__":
    main()
