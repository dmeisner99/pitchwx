"""Tests for the wxOBA prototype (scripts/weather_woba_2026.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import weather_woba_2026 as w  # noqa: E402

K = np.sqrt(0.5)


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
    # straight to center field with the wind blowing out to center: all tailwind
    b = w.add_ball_wind(_ball(w.HOME_X, w.HOME_Y - d, 10.0, 0.0))
    assert b.spray.iloc[0] == pytest.approx(0.0)
    assert b.tailwind.iloc[0] == pytest.approx(10.0)
    # to right field (45 deg) with the wind blowing out to right: all tailwind
    b = w.add_ball_wind(_ball(w.HOME_X + d * K, w.HOME_Y - d * K, 10 * K, 10 * K))
    assert b.spray.iloc[0] == pytest.approx(45.0)
    assert b.tailwind.iloc[0] == pytest.approx(10.0)
    assert b.xwind.iloc[0] == pytest.approx(0.0, abs=1e-9)
    # to left field with the same wind: a pure crosswind
    b = w.add_ball_wind(_ball(w.HOME_X - d * K, w.HOME_Y - d * K, 10 * K, 10 * K))
    assert b.spray.iloc[0] == pytest.approx(-45.0)
    assert b.tailwind.iloc[0] == pytest.approx(0.0, abs=1e-9)


def _synthetic_balls(n=3000, games=60, seed=0):
    rng = np.random.default_rng(seed)
    b = pd.DataFrame({
        "game_pk": rng.integers(0, games, n),
        "launch_speed": rng.normal(90, 12, n),
        "launch_angle": rng.normal(12, 25, n),
        "stand": rng.choice(["L", "R"], n),
        "venue_name": rng.choice(["Park A", "Park B"], n),
        "spray": rng.uniform(-45, 45, n),
        "tailwind": rng.normal(0, 5, n),
        "xwind": rng.normal(0, 5, n),
    })
    b["dpark"] = rng.normal(0, 2, b.game_pk.nunique()).take(pd.factorize(b.game_pk)[0])
    # home-run chance rises with exit velocity, a fly-ball angle, thin air and a tailwind
    z = (0.25 * (b.launch_speed - 100) - ((b.launch_angle - 28) / 8) ** 2
         - 0.15 * b.dpark + 0.05 * b.tailwind)
    hr = rng.random(n) < 1 / (1 + np.exp(-z))
    single = ~hr & (rng.random(n) < 0.25)
    b["woba_value"] = np.where(hr, 2.0, np.where(single, 0.9, 0.0))
    return b


def test_credits_are_bounded_signed_and_centered():
    b = _synthetic_balls()
    parks = sorted(b.venue_name.unique())
    pred = w.crossfit(b, parks, "woba_value", scenarios={"dense": {"dpark": lambda s: s + 3}})
    assert pred["actual"].min() >= 0 and pred["actual"].max() <= 2.0
    assert (pred["dense"] <= pred["actual"] + 1e-12).all()       # denser air never helps
    c = w.credits(b, parks)
    assert np.allclose(c.credit, c.credit_air + c.credit_wind)
    assert np.allclose(c.credit.groupby(b.venue_name).mean(), 0.0, atol=1e-12)
