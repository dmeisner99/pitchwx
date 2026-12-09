"""Statistics used in the white paper: movement vs. air density.

Each pitch's movement is expressed relative to the same pitcher's average for
that pitch type (the scripts run one park at a time, so the baseline is that
pitcher at that park), so the pitcher's own arsenal is the baseline. The
paper's main model uses same-month averages (add_month_deviations), because
pitch shapes drift during a season; full-season averages (add_deviations) are
kept for comparison. Physics predicts a slope near 1.0 (1% denser air, 1%
more spin-induced movement).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EXCLUDED_PITCH_TYPES = {"EP", "FA", "PO", "UN"}  # eephus, position players, pitchouts, unknown

PITCH_GROUPS = [
    ("Four-seam", {"FF"}), ("Sinker", {"SI"}), ("Cutter", {"FC"}), ("Slider", {"SL"}),
    ("Sweeper", {"ST"}), ("Curveball", {"CU", "KC"}), ("Changeup", {"CH"}), ("Splitter", {"FS"}),
]


def filter_pitches(df: pd.DataFrame, min_pitches: int = 30) -> pd.DataFrame:
    """Drop position-player and junk pitches, and thin pitcher-pitch-season groups."""
    df = df[~df["pitch_type"].isin(EXCLUDED_PITCH_TYPES) & (df["release_speed"] >= 60)]
    df = df.dropna(subset=["pfx_x", "pfx_z", "air_density"])
    n = df.groupby(["pitcher", "pitch_type", "season"])["pitch_type"].transform("size")
    return df[n >= min_pitches].copy()


def add_deviations(df: pd.DataFrame) -> pd.DataFrame:
    """Percent movement vs. the pitcher's season average, and percent density vs. the season.

    The density baseline is the season mean of the rows passed in, so call this
    one park at a time for a park-season baseline.
    """
    df = df.copy()
    df["movement_in"] = np.hypot(df["pfx_x"], df["pfx_z"]) * 12.0
    g = df.groupby(["pitcher", "pitch_type", "season"])
    df["move_pct"] = (df["movement_in"] / g["movement_in"].transform("mean") - 1) * 100
    df["spin_dev"] = (df["release_spin_rate"] - g["release_spin_rate"].transform("mean")) / 100
    df["velo_dev"] = df["release_speed"] - g["release_speed"].transform("mean")
    rho_mean = df.groupby("season")["air_density"].transform("mean")
    df["density_pct"] = (df["air_density"] / rho_mean - 1) * 100
    return df


MONTH_KEY = ["pitcher", "pitch_type", "season", "month"]


def add_month_deviations(df: pd.DataFrame, min_pitches: int = 20) -> pd.DataFrame:
    """Deviations from the pitcher's same-month average for that pitch type.

    Adds move_pct, density_pct, spin_dev and velo_dev (same names as add_deviations,
    so the fitting code is shared) and drops groups with fewer than min_pitches.
    """
    df = df.copy()
    df["month"] = pd.to_datetime(df["game_date"]).dt.month
    if "movement_in" not in df:
        df["movement_in"] = np.hypot(df["pfx_x"], df["pfx_z"]) * 12.0
    df = df[df.groupby(MONTH_KEY)["movement_in"].transform("size") >= min_pitches].copy()
    g = df.groupby(MONTH_KEY)
    df["move_pct"] = (df["movement_in"] / g["movement_in"].transform("mean") - 1) * 100
    df["density_pct"] = (df["air_density"] / g["air_density"].transform("mean") - 1) * 100
    df["spin_dev"] = (df["release_spin_rate"] - g["release_spin_rate"].transform("mean")) / 100
    df["velo_dev"] = df["release_speed"] - g["release_speed"].transform("mean")
    return df


SWING_DESCRIPTIONS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip",
                      "hit_into_play", "foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFF_DESCRIPTIONS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
CSW_DESCRIPTIONS = {"called_strike", "swinging_strike", "swinging_strike_blocked"}


def add_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Whiff % per swing (NaN when no swing), CSW % per pitch, pitcher run value per 100."""
    df = df.copy()
    desc = df["description"].fillna("")
    whiff = desc.isin(WHIFF_DESCRIPTIONS).astype(float) * 100
    df["whiff"] = whiff.where(desc.isin(SWING_DESCRIPTIONS))
    df["csw"] = desc.isin(CSW_DESCRIPTIONS).astype(float) * 100
    df["rv"] = -df["delta_run_exp"] * 100
    return df


def clustered_ols(df: pd.DataFrame, x_cols: list[str], y_col: str = "move_pct",
                  cluster: str = "game_pk") -> dict:
    """OLS with cluster-robust standard errors (Cameron & Miller, 2015).

    Returns coefficients and standard errors keyed by column name, plus counts.
    """
    d = df.dropna(subset=[y_col, *x_cols])
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in x_cols])
    y = d[y_col].to_numpy(float)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for idx in d.groupby(cluster).indices.values():
        score = X[idx].T @ resid[idx]
        meat += np.outer(score, score)
    n_clusters = d[cluster].nunique()
    cov = xtx_inv @ meat @ xtx_inv * n_clusters / (n_clusters - 1)
    se = np.sqrt(np.diag(cov))
    names = ["const", *x_cols]
    return {"coef": dict(zip(names, beta, strict=True)), "se": dict(zip(names, se, strict=True)),
            "n": len(d), "clusters": n_clusters}


def inverse_variance_pool(estimates: list[float], ses: list[float]) -> tuple[float, float]:
    """Fixed-effect (inverse-variance) combination of independent estimates."""
    w = 1 / np.square(np.asarray(ses, dtype=float))
    est = float(np.sum(w * np.asarray(estimates, dtype=float)) / np.sum(w))
    return est, float(1 / np.sqrt(np.sum(w)))
