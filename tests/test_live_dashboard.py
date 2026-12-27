"""Run the live page's JavaScript in Node on synthetic data and compare it with Python."""

import json
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitchwx.lidom import alerts
from pitchwx.lidom.narrate import wind_words
from pitchwx.weather.density import density_from_metar
from pitchwx.weather.wind import field_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lidom_air_norms as norms  # noqa: E402

CORE = ROOT / "dashboard" / "lidom-core.js"
PAGE = ROOT / "dashboard" / "live.html"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def run_core(expression, payload=None):
    script = (f"{CORE.read_text(encoding='utf-8')}\nconst input = {json.dumps(payload)};\n"
              f"console.log(JSON.stringify({expression}));")
    done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@needs_node
def test_air_density_matches_python():
    reports = [[89.6, 71.6, 29.94, 26.0], [68.0, 66.2, 30.12, 505.0], [95.0, 50.0, 29.7, 5200.0]]
    got = run_core("input.map((r) => airDensity(...r))", reports)
    assert got == pytest.approx([float(density_from_metar(*r)) for r in reports], abs=1e-9)


@needs_node
def test_wind_words_match_python():
    english = {"out_center": "out to center field", "out_right": "out to right field",
               "out_left": "out to left field", "cross_right": "across the field toward right",
               "cross_left": "across the field toward left", "in_left": "in from left field",
               "in_right": "in from right field", "in_center": "in from center field"}
    for degrees in range(0, 360, 10):
        out, cross, _ = field_components(degrees, 10.0, 43.0)
        wind = {"speed_mph": 10.0, "out_mph": float(out), "cross_mph": float(cross)}
        key = run_core("windKey(input, 10, 43)", degrees)
        assert english[key] in wind_words(wind)[0]
    assert run_core("windKey(null, 5, 43)") is None and run_core("windKey(90, 0, 43)") is None


@needs_node
def test_live_flags_match_the_slack_rules():
    rng = np.random.default_rng(7)
    base = {"FF": {"n": 100, "mph": 95.0, "inches": 20.0}}
    frame = pd.DataFrame([{"pitcher_id": 1, "pitcher_name": "Synthetic", "pitch_type": "FF",
                           "pitches": 100, "baseline_movement_in": 20.0,
                           "baseline_speed_mph": 95.0}])
    found = set()
    for outing in range(60):
        n = 40
        mph = 95 + rng.normal(0, 0.8, n) - rng.uniform(0, 4) * (np.arange(n) > 15)
        inches = 20 + rng.normal(0, 1.5, n) - rng.uniform(0, 5)
        pitches = pd.DataFrame({
            "game_pk": outing, "pitcher_id": 1, "pitcher_name": "Synthetic", "half": "top",
            "inning": 1, "at_bat_index": np.arange(n) // 5, "pitch_number": np.arange(n) % 5,
            "pitch_type": "FF", "start_speed": mph, "movement_in": inches,
            "start_time_utc": [pd.Timestamp("2026-12-27T21:00Z") + timedelta(seconds=30 * i)
                               for i in range(n)]})
        python = {(a.rule, a.pitch_count) for a in alerts.find_alerts(pitches, frame, -1.0)}
        rows = [{"type": "FF", "mph": float(v), "inches": float(m)}
                for v, m in zip(mph, inches, strict=True)]
        page = run_core("""(() => { const seen = {};
            for (let i = 1; i <= input.rows.length; i++) {
              const w = fastballWatch(input.rows.slice(0, i), input.base, input.base, 0.99, 1);
              if (w.flags.includes("fading") && w.flags.includes("light") && !seen.light
                  && !seen.fading) seen.light = 0;
              for (const f of w.flags) if (!(f in seen)) seen[f] = i;
            } return seen; })()""", {"rows": rows, "base": base})
        assert {(rule, at) for rule, at in page.items() if at} == python
        found |= {rule for rule, _ in python}
    assert found == {"light", "fading", "flat"}


@needs_node
def test_page_and_slack_use_the_same_thresholds():
    live = run_core("LIVE")
    assert (live["window"], live["first"]) == (alerts.WINDOW, alerts.FIRST)
    assert (live["light"], live["fading"], live["flat"]) == (
        alerts.LIGHT_MPH, alerts.FADING_MPH, alerts.FLAT_IN)
    assert live["cost"] == {rule: cost for rule, (cost, _) in alerts.MLB_COST.items()}


@needs_node
def test_air_effect_compares_tonight_with_a_pitchers_usual_air():
    person = {"id": 1, "stats": [{"splits": [
        {"date": "2026-12-01", "game": {"gamePk": 10}, "stat": {"numberOfPitches": 30}},
        {"date": "2026-12-05", "game": {"gamePk": 11}, "stat": {"numberOfPitches": 10}},
        {"date": "2026-12-27", "game": {"gamePk": 12}, "stat": {"numberOfPitches": 90}}]}]}
    usual = run_core("usualAir(input, '2026-12-27', {10: 1.16, 11: 1.12, 12: 1.0})", person)
    assert usual == pytest.approx(1.15)
    moves = {"FF": {"n": 60, "inches": 18.0}, "CU": {"n": 30, "inches": 22.0},
             "CH": {"n": 4, "inches": 30.0}}
    thin = run_core("airEffect(1.127, 1.15, input, 1.15)", moves)
    assert thin["pct"] == pytest.approx(-2.0) and thin["helps"] is False
    assert (thin["size"], thin["type"]) == ("more", "CU")  # four changeups are too few
    assert thin["inches"] == pytest.approx(-0.44)
    assert run_core("airEffect(1.153, 1.15, {}, 1.15).size") == "same"
    assert run_core("airEffect(1.15, null, {}, 1.15)") is None


@needs_node
def test_live_feed_is_read_by_side_and_in_order():
    def play(half, pid, kinds):
        return {"about": {"halfInning": half, "inning": 1},
                "matchup": {"pitcher": {"id": pid, "fullName": f"Arm {pid}"},
                            "pitchHand": {"code": "L"}},
                "playEvents": [{"isPitch": False}] + [
                    {"isPitch": True, "details": {"type": {"code": k}},
                     "pitchData": {"startSpeed": 90.0, "breaks": {
                         "breakHorizontal": -3.0, "breakVerticalInduced": 4.0}}} for k in kinds]}
    feed = {"liveData": {"plays": {"allPlays": [
        play("top", 1, ["FF", "SL"]), play("bottom", 2, ["SI"]), play("top", 3, ["FF"])]}}}
    rows = run_core("livePitches(input)", feed)
    assert [r["pid"] for r in rows] == [1, 1, 2, 3] and rows[0]["inches"] == 5.0
    home = run_core("usedTonight(livePitches(input), 'home')", feed)
    assert [(u["pid"], u["pitches"]) for u in home] == [(1, 2), (3, 1)]
    moves = run_core("finishMoves(addMoves({}, livePitches(input), 1.1, 1.21)[1])", feed)
    assert moves["FF"]["inches"] == pytest.approx(5.5)  # put into denser reference air


def test_air_norms_hold_weather_only():
    air = pd.DataFrame({
        "game_pk": [1, 1, 2], "air_segment": [0, 1, 0], "venue_id": [3049, 3049, 3051],
        "rho": [1.16, 1.14, 1.12],
        "first_pitch_utc": pd.to_datetime(["2026-12-01", "2026-12-08", "2026-12-20"], utc=True)})
    out = norms.air_norms(air)
    assert out["games"] == {"1": 1.16, "2": 1.12} and out["through"] == "2026-12-20"
    assert out["parks"]["3049"]["mean"] == pytest.approx(1.15)
    shipped = json.loads((ROOT / "dashboard" / "lidom-air.json").read_text(encoding="utf-8"))
    assert set(shipped) == {"through", "ref", "stations", "parks", "games"}
    assert all(1.0 < rho < 1.25 for rho in shipped["games"].values())


def test_live_page_has_no_keys_and_both_languages():
    html = PAGE.read_text(encoding="utf-8")
    assert "DEEPSEEK" not in html and "hooks.slack" not in html
    assert 'src="lidom-core.js"' in html and "Español" in html and "English" in html
