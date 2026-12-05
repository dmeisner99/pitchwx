import numpy as np
import pandas as pd
import pytest

from pitchwx.analysis import add_deviations, clustered_ols, filter_pitches, inverse_variance_pool


def _synthetic(slope=1.0, games=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        rho = 1.2 * (1 + rng.normal(0, 0.03))
        for p in range(4):
            for _ in range(40):
                spin = 2400 + rng.normal(0, 60)
                move = (12 + p) * (1 + slope * (rho / 1.2 - 1)) + rng.normal(0, 0.8)
                rows.append(dict(game_pk=g, pitcher=p, pitch_type="SL", season=2025,
                                 air_density=rho, pfx_x=move / 12, pfx_z=0.0,
                                 release_spin_rate=spin, release_speed=85 + rng.normal(0, 1)))
    return pd.DataFrame(rows)


def test_recovers_known_slope():
    df = add_deviations(filter_pitches(_synthetic(slope=1.0)))
    fit = clustered_ols(df, ["density_pct", "spin_dev", "velo_dev"])
    assert fit["coef"]["density_pct"] == pytest.approx(1.0, abs=0.1)
    assert fit["clusters"] == 200


def test_filter_drops_position_players_and_thin_groups():
    df = _synthetic(games=2)
    df.loc[df.index[:5], "pitch_type"] = "EP"
    out = filter_pitches(df, min_pitches=30)
    assert "EP" not in set(out.pitch_type)


def test_inverse_variance_pool():
    est, se = inverse_variance_pool([0.74, 0.67], [0.07, 0.06])
    assert 0.67 < est < 0.74
    assert se < 0.06
