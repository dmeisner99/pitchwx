import copy

import pandas as pd
import pytest

from pitchwx.ingest.gamefeed import (
    game_context,
    parse_roof_closed,
    pitch_times,
    roof_closed_flag,
)
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import from_metar

FEED = {
    "gameData": {
        "game": {"pk": 1},
        "venue": {"id": 680, "name": "T-Mobile Park",
                  "location": {"azimuthAngle": 45.0, "elevation": 10},
                  "fieldInfo": {"roofType": "Retractable"}},
        "weather": {"condition": "Roof Closed", "temp": "62", "wind": "0 mph, None"},
    },
    "liveData": {"plays": {"allPlays": [
        {"about": {"atBatIndex": 0}, "playEvents": [
            {"isPitch": False, "startTime": "2025-06-01T02:09:00Z"},
            {"isPitch": True, "pitchNumber": 1, "startTime": "2025-06-01T02:10:05Z"},
            {"isPitch": True, "pitchNumber": 2, "startTime": "2025-06-01T02:10:30Z"},
        ]},
        {"about": {"atBatIndex": 1}, "playEvents": [
            {"isPitch": True, "pitchNumber": 1, "startTime": "2025-06-01T03:05:00Z"},
        ]},
    ]}},
}


def test_game_context():
    ctx = game_context(FEED)
    assert ctx["roof_closed"] is True
    assert ctx["cf_bearing_deg"] == 45.0
    assert ctx["weather_temp_f"] == 62


def _with_condition(condition):
    feed = copy.deepcopy(FEED)
    if condition is None:
        feed["gameData"]["weather"].pop("condition", None)
    else:
        feed["gameData"]["weather"]["condition"] = condition
    return feed


def test_game_context_missing_condition_is_unknown():
    assert game_context(_with_condition(None))["roof_closed"] is None
    assert game_context(_with_condition(""))["roof_closed"] is None
    assert game_context(_with_condition("Clear"))["roof_closed"] is False


def test_parse_roof_closed_preserves_unknown_values():
    parsed = parse_roof_closed(pd.Series(["True", "false", "", None, "unknown", "1", "0"]))
    assert parsed.dtype == "boolean"
    assert bool(parsed.iloc[0]) is True
    assert bool(parsed.iloc[1]) is False
    assert parsed.iloc[2:5].isna().all()
    assert bool(parsed.iloc[5]) is True
    assert bool(parsed.iloc[6]) is False


def test_roof_closed_flag_falls_back_to_outdoor_for_unknown():
    flag = roof_closed_flag(pd.Series(["true", "false", None, "", "unknown"]))
    assert flag.dtype == bool
    assert flag.tolist() == [True, False, False, False, False]


def test_pitch_times_match_statcast_keys():
    t = pitch_times(FEED)
    assert list(t["at_bat_number"]) == [1, 1, 2]
    assert list(t["pitch_number"]) == [1, 2, 1]


def _seattle(roof_closed: bool):
    pitches = pd.DataFrame({"game_pk": [1, 1, 1], "inning": [1, 1, 1],
                            "inning_topbot": ["Top"] * 3, "at_bat_number": [1, 1, 2],
                            "pitch_number": [1, 2, 1]})
    schedule = pd.DataFrame({"game_pk": [1], "start_utc": [pd.Timestamp("2025-06-01T02:10Z")]})
    metars = pd.DataFrame({
        "valid": pd.to_datetime(["2025-06-01T01:53Z", "2025-06-01T02:53Z"], utc=True),
        "tmpf": [62.0, 60.0], "dwpf": [50.0, 50.0], "alti": [30.05, 30.06],
        "drct": [200, 210], "sknt": [10, 8],
    })
    games = pd.DataFrame([{**game_context(FEED), "roof_closed": roof_closed}])
    park = pd.Series({"elevation_ft": 10, "cf_bearing_deg": float("nan"), "roof": "umbrella"})
    return attach_weather(pitches, schedule, from_metar(metars, 10, "BFI"), park,
                          exact_times=pitch_times(FEED), games=games)


def test_exact_pitch_times_pick_the_right_observation():
    out = _seattle(False)
    # Third pitch is at 03:05Z per the feed (not the inning estimate), so it gets 02:53Z.
    assert out["obs_time_utc"].dt.strftime("%H:%M").tolist() == ["01:53", "01:53", "02:53"]


def test_umbrella_roof_keeps_density_and_zeroes_wind_when_closed():
    open_, closed = _seattle(False), _seattle(True)
    assert closed["air_density"].tolist() == pytest.approx(open_["air_density"].tolist())
    assert (closed["wind_out_mph"] == 0).all()
    assert open_["wind_out_mph"].abs().gt(0).all()  # bearing taken from the feed


def _retractable(condition, onsite=False):
    pitches = pd.DataFrame({"game_pk": [1], "inning": [1], "inning_topbot": ["Top"],
                            "at_bat_number": [1], "pitch_number": [1]})
    schedule = pd.DataFrame({"game_pk": [1],
                             "start_utc": [pd.Timestamp("2025-06-01T02:10Z")]})
    metars = pd.DataFrame({
        "valid": pd.to_datetime(["2025-06-01T01:53Z"], utc=True),
        "tmpf": [62.0], "dwpf": [50.0], "alti": [30.05], "drct": [200], "sknt": [10],
    })
    obs = from_metar(metars, 10, "BFI")
    if onsite:
        obs["source"] = "onsite:kestrel"
    games = pd.DataFrame([game_context(_with_condition(condition))])
    park = pd.Series({"elevation_ft": 10, "cf_bearing_deg": float("nan"),
                      "roof": "retractable"})
    return attach_weather(pitches, schedule, obs, park, games=games)


def test_retractable_roof_unknown_is_blank_without_onsite_data():
    for condition in (None, "", "Roof Closed"):
        out = _retractable(condition)
        assert out["air_density"].isna().all()
        assert out["wind_out_mph"].isna().all()
    assert _retractable("Clear")["air_density"].notna().all()


def test_retractable_roof_unknown_uses_onsite_observations():
    out = _retractable(None, onsite=True)
    assert out["air_density"].notna().all()
    assert out["wind_out_mph"].notna().all()
