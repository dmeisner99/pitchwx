"""Within fixed-effects OLS with game-clustered standard errors.

Shared by the MLB movement-channel script and the LIDOM movement test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def within(df: pd.DataFrame, cols: list[str], fe: str) -> pd.DataFrame:
    """Demean `cols` within fixed-effect group `fe`."""
    return df[cols] - df.groupby(fe)[cols].transform("mean")


def fit(
    df: pd.DataFrame,
    y: str,
    xs: list[str],
    controls: list[str],
    fe: str = "fe",
) -> pd.DataFrame:
    """Within-FE OLS of y on xs + controls; game-clustered SEs for xs."""
    cols = [y] + xs + controls
    d = df[cols + [fe, "game_pk"]].dropna(subset=cols)  # copy only what the fit uses
    w = within(d, cols, fe)
    X = w[xs + controls].to_numpy(float)
    Y = w[y].to_numpy(float)
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    e = Y - X @ beta
    s = pd.DataFrame(X * e[:, None]).groupby(d.game_pk.to_numpy()).sum().to_numpy()
    V = xtx_inv @ (s.T @ s) @ xtx_inv
    se = np.sqrt(np.diag(V)[:len(xs)])
    return pd.DataFrame({
        "term": xs,
        "coef": beta[:len(xs)],
        "se": se,
        "n": len(d),
        "mean_y": d[y].mean(),
    })
