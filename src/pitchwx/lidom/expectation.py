"""Air-adjusted expectations for a pitcher's movement and velocity.

Baseline: a pitcher's mean movement_in for a pitch type in the LIDOM season
(minimum 25 pitches; otherwise no expectation). The air adjustment uses the
movement-per-1%-density coefficient (default 1.00, configurable):

    expected_movement = baseline_movement * (1 + coef * dair_pct / 100)

Velocity expectation is simply the pitcher's mean start_speed (no air term).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DEFAULT_MOVEMENT_COEF, MIN_PITCH_TYPE_BASELINE, movement_coefficient


def pitcher_baselines(
    pitches: pd.DataFrame,
    min_pitches: int = MIN_PITCH_TYPE_BASELINE,
    coef: float | None = None,
) -> pd.DataFrame:
    """Per pitcher x pitch type movement and velocity baselines."""
    columns = [
        "pitcher_id", "pitcher_name", "pitch_type", "pitches", "baseline_movement_in",
        "baseline_speed_mph", "baseline_extension_in",
    ]
    if pitches is None or pitches.empty:
        return pd.DataFrame(columns=columns)
    df = pitches
    if "pitch_type" not in df.columns:
        return pd.DataFrame(columns=columns)
    df = df.copy()
    df["movement_in"] = pd.to_numeric(df["movement_in"], errors="coerce")
    df["start_speed"] = pd.to_numeric(df["start_speed"], errors="coerce")
    df["extension"] = (
        pd.to_numeric(df["extension"], errors="coerce")
        if "extension" in df
        else pd.Series(float("nan"), index=df.index)
    )
    if "dair_pct" in df.columns:
        c = movement_coefficient() if coef is None else float(coef)
        dair = pd.to_numeric(df["dair_pct"], errors="coerce").fillna(0.0)
        df["air_neutral_movement"] = df["movement_in"] / (1.0 + c * dair / 100.0)
        movement_column = "air_neutral_movement"
    else:
        movement_column = "movement_in"
    grouped = df.dropna(subset=["pitcher_id", "pitch_type"]).groupby(
        ["pitcher_id", "pitch_type"], as_index=False
    ).agg(
        pitcher_name=("pitcher_name", "first"),
        pitches=("pitch_type", "size"),
        baseline_movement_in=(movement_column, "mean"),
        baseline_speed_mph=("start_speed", "mean"),
        baseline_extension_in=("extension", "mean"),
    )
    return grouped[grouped["pitches"] >= min_pitches][columns].reset_index(drop=True)


def load_season_baselines(
    season: int, data_dir: str | Path, coef: float | None = None,
) -> pd.DataFrame:
    """Load a season's pitches and game air, join, and build baselines.

    Air is measured against one league-wide density (the mean of the season's
    game rows), so a pitcher moving between parks is adjusted for the parks'
    different elevations as well as for the weather. That reference is returned
    in ``attrs["ref_rho"]``.
    """
    folder = Path(data_dir)
    pitches_path = folder / f"lidom_pitches_{season}.parquet"
    air_path = folder / f"lidom_game_air_{season}.parquet"
    if not pitches_path.exists():
        raise SystemExit(f"Missing {pitches_path}; run scripts/lidom_backfill.py first")
    if not air_path.exists():
        raise SystemExit(f"Missing {air_path}; run scripts/lidom_backfill.py first")
    pitch_df = pd.read_parquet(pitches_path)
    air_df = pd.read_parquet(air_path)
    if "air_segment" not in pitch_df.columns:
        pitch_df["air_segment"] = 0
    if "air_segment" not in air_df.columns:
        air_df["air_segment"] = 0
    pitch_df["air_segment"] = pd.to_numeric(pitch_df["air_segment"], errors="coerce").fillna(0)
    air_df["air_segment"] = pd.to_numeric(air_df["air_segment"], errors="coerce").fillna(0)
    ref_rho = None
    if "rho" in air_df.columns:
        rho = pd.to_numeric(air_df["rho"], errors="coerce")
        if rho.notna().any():
            ref_rho = float(rho.mean())
            air_df["dair_pct"] = (rho / ref_rho - 1.0) * 100.0
    keep = ["game_pk", "air_segment"]
    if "dair_pct" in air_df.columns:
        keep.append("dair_pct")
    joined = pitch_df.merge(
        air_df[keep].drop_duplicates(["game_pk", "air_segment"]),
        on=["game_pk", "air_segment"],
        how="left",
    )
    baselines = pitcher_baselines(joined, coef=coef)
    baselines.attrs["ref_rho"] = ref_rho
    return baselines


def expected_movement(
    baseline_movement_in: float, dair_pct: float, coef: float | None = None
) -> float:
    """Air-adjusted expected movement (inches) for a 1% density change."""
    c = movement_coefficient() if coef is None else coef
    return float(baseline_movement_in) * (1.0 + c * float(dair_pct) / 100.0)


def expected_velocity(baseline_speed_mph: float) -> float:
    """Expected start speed; velocity has no air adjustment."""
    return float(baseline_speed_mph)


def look_up_baseline(
    baselines: pd.DataFrame, pitcher_id: int, pitch_type: str
) -> pd.Series | None:
    """Find one pitcher x pitch type baseline row, or None when unavailable."""
    if baselines is None or baselines.empty:
        return None
    hit = baselines[
        (baselines["pitcher_id"] == pitcher_id)
        & (baselines["pitch_type"] == pitch_type)
    ]
    if hit.empty:
        return None
    return hit.iloc[0]


__all__ = [
    "DEFAULT_MOVEMENT_COEF",
    "expected_movement",
    "expected_velocity",
    "load_season_baselines",
    "look_up_baseline",
    "pitcher_baselines",
]
