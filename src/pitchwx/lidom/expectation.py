"""Air-adjusted expectations for a pitcher's movement and velocity.

Baseline: a pitcher's mean movement_in for a pitch type in the LIDOM season
(minimum 25 pitches; otherwise no expectation). The air adjustment uses the
movement-per-1%-density coefficient (default 1.00, configurable):

    expected_movement = baseline_movement * (1 + coef * dair_pct / 100)

Velocity expectation is simply the pitcher's mean start_speed (no air term).
"""

from __future__ import annotations

import pandas as pd

from .config import DEFAULT_MOVEMENT_COEF, MIN_PITCH_TYPE_BASELINE, movement_coefficient


def pitcher_baselines(
    pitches: pd.DataFrame, min_pitches: int = MIN_PITCH_TYPE_BASELINE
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
    grouped = df.dropna(subset=["pitcher_id", "pitch_type"]).groupby(
        ["pitcher_id", "pitch_type"], as_index=False
    ).agg(
        pitcher_name=("pitcher_name", "first"),
        pitches=("pitch_type", "size"),
        baseline_movement_in=("movement_in", "mean"),
        baseline_speed_mph=("start_speed", "mean"),
        baseline_extension_in=("extension", "mean"),
    )
    return grouped[grouped["pitches"] >= min_pitches][columns].reset_index(drop=True)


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
    "look_up_baseline",
    "pitcher_baselines",
]
