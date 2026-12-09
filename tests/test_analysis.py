import numpy as np
import pandas as pd
import pytest

from pitchwx.analysis import (
    add_deviations,
    add_month_deviations,
    add_outcomes,
    clustered_ols,
    filter_pitches,
    inverse_variance_pool,
)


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


def test_month_deviations_use_same_month_average():
    rows = []
    for month, move, rho in [(4, 1.0, 1.25), (8, 1.5, 1.15)]:
        for i in range(20):
            rows.append({"pitcher": 1, "pitch_type": "FF", "season": 2025,
                         "game_date": f"2025-{month:02d}-10", "pfx_x": 0.0,
                         "pfx_z": move * (1.1 if i % 2 else 0.9), "air_density": rho,
                         "release_spin_rate": 2400.0, "release_speed": 94.0})
    d = add_month_deviations(pd.DataFrame(rows))
    # each month is centred on its own mean, so the April/August shape change drops out
    assert d.groupby("month")["move_pct"].mean().abs().max() < 1e-9
    assert set(d["move_pct"].round(6)) == {-10.0, 10.0}
    # one air density per month, so every density deviation is zero (to rounding)
    assert np.allclose(d["density_pct"], 0.0, atol=1e-9)


def test_month_deviations_drop_thin_months():
    base = {"pitcher": 1, "pitch_type": "SL", "season": 2025, "pfx_x": 0.5, "pfx_z": 0.1,
            "air_density": 1.2, "release_spin_rate": 2500.0, "release_speed": 85.0}
    df = pd.DataFrame([{**base, "game_date": "2025-05-01"}] * 25
                      + [{**base, "game_date": "2025-06-01"}] * 5)
    assert set(add_month_deviations(df)["month"]) == {5}


def test_outcomes():
    df = pd.DataFrame({"description": ["swinging_strike", "foul", "ball", "called_strike"],
                       "delta_run_exp": [-0.05, -0.03, 0.04, -0.06]})
    out = add_outcomes(df)
    assert out["whiff"].tolist()[:2] == [100.0, 0.0]
    assert out["whiff"].isna().tolist() == [False, False, True, True]
    assert out["csw"].tolist() == [100.0, 0.0, 0.0, 100.0]
    assert out["rv"].round(6).tolist() == [5.0, 3.0, -4.0, 6.0]
