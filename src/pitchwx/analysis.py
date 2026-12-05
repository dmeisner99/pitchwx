"""Statistics used in the white paper: movement vs. air density.

Each pitch's movement is expressed relative to the same pitcher's average for
that pitch type, park and season, so the pitcher's own arsenal is the
baseline. Air density is expressed relative to the park-season average.
Physics predicts a slope near 1.0 (1% denser air, 1% more spin-induced
movement).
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
    """Percent movement vs. the pitcher's own average, and percent density vs. park-season."""
    df = df.copy()
    df["movement_in"] = np.hypot(df["pfx_x"], df["pfx_z"]) * 12.0
    g = df.groupby(["pitcher", "pitch_type", "season"])
    df["move_pct"] = (df["movement_in"] / g["movement_in"].transform("mean") - 1) * 100
    df["spin_dev"] = (df["release_spin_rate"] - g["release_spin_rate"].transform("mean")) / 100
    df["velo_dev"] = df["release_speed"] - g["release_speed"].transform("mean")
    rho_mean = df.groupby("season")["air_density"].transform("mean")
    df["density_pct"] = (df["air_density"] / rho_mean - 1) * 100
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
