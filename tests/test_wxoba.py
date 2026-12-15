"""Tests for wxOBA (scripts/wxoba.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wxoba as w  # noqa: E402

K = np.sqrt(0.5)


@pytest.fixture(autouse=True)
def small_trees(monkeypatch):
    """Fewer trees keep the model tests fast; the method is the same. fit() drops rows with
    zero weight, so a leaf of 16 rows here holds about as many balls as 40 did before."""
    monkeypatch.setattr(w, "TREES", {**w.TREES, "max_iter": 60, "min_samples_leaf": 16})


def test_wind_strings_to_field_components():
    s = pd.Series(["10 mph, Out To CF", "10 mph, In From LF", "8 mph, L To R",
                   "0 mph, Calm", "5 mph, Varies", "0 mph, None", None])
    c = w.wind_components(s)
    assert np.allclose(c.wind_out, [10, -10 * K, 0, 0, 0, 0, 0])
    assert np.allclose(c.wind_cross, [0, 10 * K, 8, 0, 0, 0, 0])


def _ball(hc_x, hc_y, out, cross):
    return pd.DataFrame({"hc_x": [hc_x], "hc_y": [hc_y], "wind_out": [out], "wind_cross": [cross]})


def test_tailwind_along_the_balls_path():
    d = 100.0
    b = w.add_ball_wind(_ball(w.HOME_X, w.HOME_Y - d, 10.0, 0.0))        # to center, wind out
    assert b.spray.iloc[0] == pytest.approx(0.0)
    assert b.tailwind.iloc[0] == pytest.approx(10.0)
    b = w.add_ball_wind(_ball(w.HOME_X + d * K, w.HOME_Y - d * K, 10 * K, 10 * K))  # RF, out to RF
    assert b.spray.iloc[0] == pytest.approx(45.0)
    assert b.tailwind.iloc[0] == pytest.approx(10.0)
    assert b.xwind.iloc[0] == pytest.approx(0.0, abs=1e-9)
    b = w.add_ball_wind(_ball(w.HOME_X - d * K, w.HOME_Y - d * K, 10 * K, 10 * K))  # LF: crosswind
    assert b.spray.iloc[0] == pytest.approx(-45.0)
    assert b.tailwind.iloc[0] == pytest.approx(0.0, abs=1e-9)


def _season(games=60, per_game=40, seed=0, season=2026, air_mean=0.0, first_game=0):
    """Synthetic balls in play: home runs depend on air and tailwind; grounders don't."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"game_pk": first_game + np.arange(games), "season": season,
                      "closed": False, "state": np.where(np.arange(games) % 2, "1o", "2o"),
                      "dair": rng.normal(air_mean, 2, games), "wind_out": rng.normal(0, 5, games),
                      "wind_cross": rng.normal(0, 5, games)})
    b = g.loc[np.repeat(g.index, per_game)].reset_index(drop=True)
    n = len(b)
    b["launch_speed"] = rng.normal(90, 12, n)
    b["launch_angle"] = rng.normal(12, 25, n)
    b["stand"] = rng.choice(["L", "R"], n)
    b["spray"] = rng.uniform(-45, 45, n)
    a = np.radians(b.spray)
    b["tailwind"] = b.wind_out * np.cos(a) + b.wind_cross * np.sin(a)
    b["xwind"] = -b.wind_out * np.sin(a) + b.wind_cross * np.cos(a)
    z = (0.25 * (b.launch_speed - 100) - ((b.launch_angle - 28) / 8) ** 2
         - 0.3 * b.dair + 0.08 * b.tailwind)
    hr = rng.random(n) < 1 / (1 + np.exp(-z))
    single = ~hr & (rng.random(n) < 0.25)
    b["woba_value"] = np.where(hr, 2.0, np.where(single, 0.9, 0.0))
    b["hit_distance_sc"] = (380 + 4 * (b.launch_speed - 100) - 2 * b.dair + 2 * b.tailwind
                            + rng.normal(0, 15, n))
    return b, g


def test_denser_air_never_raises_a_balls_value():
    b, g = _season()
    D = w.Design(b, sorted(g.state.unique()), [2026], wind=False)
    rows = np.arange(len(b))
    own = (b.dair.to_numpy(), b.wind_out.to_numpy(), b.wind_cross.to_numpy())
    m = w.fit(D.matrix(rows, *own, None), b.woba_value.to_numpy() / 2, np.ones(len(b)),
              D.mono, D.cats, seed=1)
    p0 = m.predict_proba(D.matrix(rows, *own, None))[:, 1]
    p1 = m.predict_proba(D.matrix(rows, own[0] + 3, own[1], own[2], None))[:, 1]
    assert (p1 <= p0 + 1e-12).all()
    assert p0.min() >= 0 and p0.max() <= 1


def test_credits_use_the_park_states_own_weather():
    b, g = _season()
    act, base = w.ensemble(b, g, wind=False, reps=2, points=40, seed=3)
    assert act.min() >= 0 and act.max() <= 2.0
    c = (act - base).mean(0)
    grounders, flies = b.launch_angle < 0, b.launch_angle.between(20, 40)
    # across data seeds this ratio runs about 0.2 to 0.35 on so few balls (real data: 0.07)
    assert np.abs(c[grounders]).mean() < 0.4 * np.abs(c[flies]).mean()
    assert np.abs(pd.Series(c).groupby(b.state).mean()).max() < 0.01   # centered, no shift
    # wind model runs and keeps its predictions in range
    act_w, base_w = w.ensemble(b, g, wind=True, reps=1, points=10, seed=3)
    assert act_w.min() >= 0 and act_w.max() <= 2.0 and np.isfinite(base_w).all()


def test_wind_reliability_shrinks_and_zeroes_bad_parks():
    rng = np.random.default_rng(5)
    rows = []
    for state, slope in (("A", 3.0), ("B", -1.0), ("C", 0.5)):
        n = 400
        d = pd.DataFrame({"state": state, "closed": False, "season": 2026,
                          "launch_speed": rng.uniform(95, 110, n),
                          "launch_angle": rng.uniform(20, 35, n), "spray": rng.uniform(-40, 40, n),
                          "dair": rng.normal(0, 2, n), "xwind": rng.normal(0, 4, n),
                          "tailwind": rng.normal(0, 6, n)})
        d["hit_distance_sc"] = 380 + 4 * (d.launch_speed - 100) + slope * d.tailwind \
            + rng.normal(0, 15, n)
        rows.append(d)
    k, t = w.wind_reliability(pd.concat(rows, ignore_index=True))
    assert k["B"] == 0.0
    assert k["A"] > k["C"] > 0
    assert (t.set_index("state").shrunk - t.set_index("state").slope).abs().max() > 0


def test_baseline_weather_is_an_unbiased_spread_sample():
    rng = np.random.default_rng(0)
    n, k = 67, 16
    wx = np.column_stack([rng.normal(0, 2, n), rng.normal(0, 5, n), rng.normal(0, 5, n)])
    assert np.array_equal(w.baseline_weather(wx[:10], k, rng), wx[:10])   # few games: all
    pick = w.baseline_weather(wx, k, rng)
    assert len(pick) == k
    assert all(any(np.array_equal(row, x) for x in wx) for row in pick)   # real games, paired
    rank = np.searchsorted(np.sort(wx[:, 0]), np.sort(pick[:, 0]))         # one per n/k band
    assert np.array_equal(rank // (n / k), np.arange(k))
    used = np.zeros(n)
    for _ in range(4000):
        for row in w.baseline_weather(wx, k, rng):
            used[np.flatnonzero((wx == row).all(1))[0]] += 1
    assert np.allclose(used / 4000, k / n, atol=0.03)   # every game equally likely: unbiased


def test_baseline_uses_the_balls_own_season():
    """A denser season is not credited as weather luck: credits center within each season."""
    b1, g1 = _season(seed=0, season=2025, air_mean=-2.0)
    b2, g2 = _season(seed=1, season=2026, air_mean=2.0, first_game=1000)
    b, g = pd.concat([b1, b2], ignore_index=True), pd.concat([g1, g2], ignore_index=True)
    act, base = w.ensemble(b, g, wind=False, reps=2, points=8, seed=3)
    c = pd.Series((act - base).mean(0))
    by_cell = c.groupby([b.state, b.season]).mean()
    assert by_cell.abs().max() < 0.01
    flies = b.launch_angle.between(20, 40)
    assert c[flies].abs().mean() > 0.01                   # credits are not all zero


def test_fit_ignores_zero_weight_rows():
    b, g = _season()
    D = w.Design(b, sorted(g.state.unique()), [2026], wind=False)
    rows = np.arange(len(b))
    own = (b.dair.to_numpy(), b.wind_out.to_numpy(), b.wind_cross.to_numpy())
    X, share = D.matrix(rows, *own, None), b.woba_value.to_numpy() / 2
    wt = np.random.default_rng(2).integers(0, 3, len(b)).astype(float)   # bootstrap-like
    m_all = w.fit(X, share, wt, D.mono, D.cats, seed=1)
    keep = wt > 0
    m_kept = w.fit(X[keep], share[keep], wt[keep], D.mono, D.cats, seed=1)
    assert np.allclose(m_all.predict_proba(X), m_kept.predict_proba(X))
