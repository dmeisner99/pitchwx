"""Offline tests for the LIDOM Phase 0 foundations."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pitchwx.ingest import gamefeed
from pitchwx.ingest import schedule as mlb_schedule
from pitchwx.lidom import config, expectation, narrate, notify, pitches, statsapi, weather

FIXTURE = Path(__file__).parent / "fixtures" / "lidom_feed.json"


def _feed() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# --- generalized schedule ---------------------------------------------------

def test_fetch_schedule_defaults_to_mlb_and_accepts_lidom(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"dates": [{"games": [{
                "gamePk": 1,
                "gameDate": "2026-12-20T23:15:00Z",
                "venue": {"id": 3049, "name": "Quisqueya"},
                "status": {"detailedState": "Scheduled"},
            }]}]}

    def fake_get(url, params, timeout):
        seen.update(params)
        return Resp()

    monkeypatch.setattr(mlb_schedule.requests, "get", fake_get)
    mlb = mlb_schedule.fetch_schedule(date(2026, 12, 20), date(2026, 12, 20))
    assert seen["sportId"] == 1
    assert "leagueId" not in seen
    assert mlb.loc[0, "game_pk"] == 1

    mlb_schedule.fetch_schedule(
        date(2026, 12, 20), date(2026, 12, 20), sport_id=17, league_id=131,
        game_types="R,L", hydrate="venue,weather,probablePitcher",
    )
    assert seen["sportId"] == 17
    assert seen["leagueId"] == 131
    assert seen["gameType"] == "R,L"
    assert seen["hydrate"] == "venue,weather,probablePitcher"


def test_lidom_schedule_parsing(monkeypatch):
    payload = {"dates": [{"date": "2026-12-20", "games": [{
        "gamePk": 777001,
        "gameDate": "2026-12-20T23:15:00Z",
        "gameType": "L",
        "status": {"detailedState": "Scheduled"},
        "venue": {"id": 3051, "name": "Estadio Cibao"},
        "teams": {
            "home": {"team": {"id": 10, "name": "Águilas Cibaeñas"},
                     "probablePitcher": {"id": 501, "fullName": "Home Starter"}},
            "away": {"team": {"id": 20, "name": "Tigres del Licey"},
                     "probablePitcher": {"id": 502, "fullName": "Away Starter"}},
        },
        "weather": {"condition": "Clear", "temp": "80", "wind": "5 mph, L To R"},
    }]}]}
    captured = {}

    def fake_get_json(url, params=None, timeout=60):
        captured.update(params)
        return payload

    monkeypatch.setattr(statsapi, "_get_json", fake_get_json)
    df = statsapi.schedule(date(2026, 12, 20))
    assert captured["sportId"] == 17
    assert captured["leagueId"] == 131
    assert captured["date"] == "2026-12-20"
    assert "probablePitcher" in captured["hydrate"]
    row = df.iloc[0]
    assert row["game_pk"] == 777001
    assert row["game_type"] == "L"
    assert row["venue_id"] == 3051
    assert row["home_probable_pitcher"] == "Home Starter"
    assert row["weather_temp_f"] == 80

    empty = statsapi.parse_schedule({"dates": []})
    assert empty.empty


def test_fetch_feed_accepts_optional_fields(monkeypatch):
    seen = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"gameData": {}}

    def fake_get(url, params=None, timeout=60):
        seen.append((url, params))
        return Resp()

    monkeypatch.setattr(gamefeed.requests, "get", fake_get)
    gamefeed.fetch_feed(123)
    gamefeed.fetch_feed(123, fields="gameData,game,venue")
    assert seen[0][1] is None
    assert seen[1][1] == {"fields": "gameData,game,venue"}


# --- feed -> tidy pitches ---------------------------------------------------

def test_feed_to_pitch_table_schema_and_values():
    df = pitches.parse_feed(_feed())
    assert list(df.columns) == pitches.PITCH_COLUMNS
    assert len(df) == 4
    assert (df["game_pk"] == 999001).all()
    assert (df["venue_id"] == 3049).all()
    assert list(df["at_bat_index"]) == [0, 0, 1, 1]
    assert list(df["pitch_number"]) == [1, 2, 1, 2]
    assert list(df["pitch_type"]) == ["FF", "SL", "CH", "CH"]
    assert list(df["half"]) == ["top", "top", "bottom", "bottom"]
    assert df["game_date_utc"].iloc[0] == pd.Timestamp("2026-12-20T23:15:00Z")
    # Count before each pitch (0-0 first), including a non-pitch automatic ball VB.
    assert list(df["balls"]) == [0, 1, 0, 2]
    assert list(df["strikes"]) == [0, 0, 0, 0]

    first = df.iloc[0]
    # Raw breakHorizontal was +12.0 in; stored sign is flipped to Statcast pfx_x.
    assert first["break_h_in"] == pytest.approx(-12.0)
    assert first["ivb_in"] == pytest.approx(5.0)
    assert first["movement_in"] == pytest.approx(math.hypot(12.0, 5.0))
    assert first["start_speed"] == pytest.approx(94.2)
    assert first["spin_rate"] == pytest.approx(2300)
    assert first["px"] == pytest.approx(-0.8)
    assert first["pz"] == pytest.approx(2.1)
    assert first["sz_top"] == pytest.approx(3.4)
    assert first["pitcher_name"] == "Pitcher One"
    assert first["stand"] == "R"
    assert first["p_throws"] == "R"

    second = df.iloc[1]
    assert second["break_h_in"] == pytest.approx(4.0)
    assert second["ivb_in"] == pytest.approx(-2.0)
    assert second["call_code"] == "called_strike"

    hit = df.iloc[3]
    assert hit["launch_speed"] == pytest.approx(88.5)
    assert hit["launch_angle"] == pytest.approx(12.0)
    assert hit["total_distance"] == pytest.approx(250.0)


def test_abs_review_attached_to_play_last_pitch():
    df = pitches.parse_feed(_feed())
    # Play-level MJ review belongs to the last pitch of the plate appearance only.
    assert not bool(df.iloc[0]["abs_challenged"])
    assert bool(df.iloc[1]["abs_challenged"])
    assert bool(df.iloc[1]["abs_overturned"])
    # Top half: away bats, home fields; home team (500) challenged.
    assert df.iloc[1]["abs_challenger_side"] == "fielding"
    # Final recorded call is the call after the challenge.
    assert df.iloc[1]["call_code"] == "called_strike"

    # Pitch-level MJ review on the final pitch of play 2, challenged by home/batting side.
    assert bool(df.iloc[3]["abs_challenged"])
    assert not bool(df.iloc[3]["abs_overturned"])
    assert df.iloc[3]["abs_challenger_side"] == "batting"
    # The non-MJ review on play 2 is ignored.
    assert not bool(df.iloc[2]["abs_challenged"])


def test_abs_review_in_additional_reviews():
    feed = _feed()
    feed["liveData"]["plays"]["allPlays"][0]["reviewDetails"] = {
        "reviewType": "MA",
        "isOverturned": False,
        "challengeTeamId": 600,
        "additionalReviews": [
            {"reviewType": "MJ", "isOverturned": True, "challengeTeamId": 500}
        ],
    }
    df = pitches.parse_feed(feed)
    assert not bool(df.iloc[0]["abs_challenged"])
    assert bool(df.iloc[1]["abs_challenged"])
    assert bool(df.iloc[1]["abs_overturned"])
    assert df.iloc[1]["abs_challenger_side"] == "fielding"


def test_empty_feed_returns_empty_schema():
    df = pitches.parse_feed({"gameData": {"game": {"pk": 1}}, "liveData": {}})
    assert df.empty
    assert list(df.columns) == pitches.PITCH_COLUMNS


# --- diff patch handling ----------------------------------------------------

def test_diff_returns_patch_applied_to_base(monkeypatch):
    ops = [
        {"op": "replace", "path": "/metaData/wait", "value": 15},
        {"op": "add", "path": "/gameData/weather/windSpeed", "value": 8},
    ]
    monkeypatch.setattr(statsapi, "_get_json", lambda url, params=None, timeout=60: ops)
    base = _feed()
    out = statsapi.diff(999001, "20261220_231500", base_feed=base)
    assert out["metaData"]["wait"] == 15
    assert out["gameData"]["weather"]["windSpeed"] == 8
    # Base feed is not mutated.
    assert base["metaData"]["wait"] == 10


def test_diff_accepts_grouped_patch_list(monkeypatch):
    grouped = [
        {"diff": [{"op": "replace", "path": "/metaData/wait", "value": 12}]},
        {"diff": [{"op": "add", "path": "/gameData/weather/windSpeed", "value": 9}]},
    ]
    monkeypatch.setattr(statsapi, "_get_json", lambda url, params=None, timeout=60: grouped)
    out = statsapi.diff(999101, "20261220_231500", base_feed=_feed())
    assert out["metaData"]["wait"] == 12
    assert out["gameData"]["weather"]["windSpeed"] == 9


def test_diff_logs_response_shape_once_per_game(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger=statsapi.__name__)
    caplog.clear()
    payloads = [
        [{"op": "replace", "path": "/metaData/wait", "value": 11}],
        {"metaData": {"wait": 11}},
    ]
    monkeypatch.setattr(statsapi, "_get_json", lambda url, params=None, timeout=60: payloads.pop(0))
    statsapi.diff(999102, "20261220_231500", base_feed=_feed())
    statsapi.diff(999102, "20261220_231600", base_feed=_feed())
    shape_logs = [r.message for r in caplog.records if "diff response shape" in r.message]
    assert len(shape_logs) == 1
    assert "999102" in shape_logs[0]
    assert "flat" in shape_logs[0]


def test_diff_returns_full_feed_when_server_sends_object(monkeypatch):
    full = _feed()
    monkeypatch.setattr(statsapi, "_get_json", lambda url, params=None, timeout=60: full)
    out = statsapi.diff(999001, "20261220_231000", base_feed=_feed())
    assert out is full


def test_diff_falls_back_to_full_feed_without_base_or_on_bad_patch(monkeypatch):
    full = _feed()
    calls = []
    monkeypatch.setattr(
        statsapi, "_get_json",
        lambda url, params=None, timeout=60: [
            {"op": "replace", "path": "/missing/nested/path", "value": 1}
        ],
    )
    monkeypatch.setattr(statsapi, "feed", lambda pk: calls.append(pk) or full)
    assert statsapi.diff(999001, "bad") is full
    assert statsapi.diff(999001, "bad", base_feed=_feed()) is full
    assert calls == [999001, 999001]


def test_poll_wait_never_faster_than_ten_seconds():
    assert statsapi.poll_wait_seconds({"metaData": {"wait": 10}}) == 10
    assert statsapi.poll_wait_seconds({"metaData": {"wait": 3}}) == 10
    assert statsapi.poll_wait_seconds({"metaData": {"wait": 20}}) == 20
    assert statsapi.poll_wait_seconds({}) == 10


# --- weather ---------------------------------------------------------------

def test_hpa_to_inhg():
    assert float(weather.hpa_to_inhg(1013.25)) == pytest.approx(29.92, abs=0.01)
    assert float(weather.hpa_to_inhg(1013.25 / 33.8639 * 33.8639)) == pytest.approx(
        29.92, abs=0.01
    )


def test_parse_live_metars():
    df = weather.parse_metars([
        {"icaoId": "MDJB", "reportTime": "2026-12-21T01:00:00Z", "temp": 24.0,
         "dewp": 20.0, "altim": 1013.25, "wdir": "VRB", "wspd": 4},
        {"icaoId": "MDST", "reportTime": "2026-12-21T01:00:00Z", "temp": "23.0",
         "dewp": "19.0", "altim": 1012.0, "wdir": 110, "wspd": "6"},
    ])
    assert list(df["station"]) == ["MDJB", "MDST"]
    assert df.loc[0, "altimeter_inhg"] == pytest.approx(29.92, abs=0.01)
    assert pd.isna(df.loc[0, "wind_from_deg"])  # VRB -> missing direction
    assert df.loc[1, "wind_from_deg"] == pytest.approx(110)
    assert df.loc[1, "wind_speed_kt"] == pytest.approx(6)


def test_lidom_parks_csv_and_missing_elevation_error():
    parks = config.load_lidom_parks()
    assert len(parks) == 5
    assert set(parks["venue_id"]) == {3049, 3051, 3054, 3055, 3057}
    # Filled from imagery and a terrain model (see the notes column).
    assert parks["elevation_ft"].between(0, 1000).all()
    assert parks["cf_bearing_deg"].between(0, 360).all()
    assert parks["home_lat"].between(17.5, 20.0).all()
    assert parks["home_lon"].between(-72.0, -68.0).all()
    # A park with blank fields still fails loudly.
    park = config.park_by_venue(3049).copy()
    park["elevation_ft"] = float("nan")
    park["cf_bearing_deg"] = float("nan")
    with pytest.raises(ValueError, match="elevation_ft"):
        weather.park_air_density(park, 24.0, 20.0, 1013.0)
    with pytest.raises(ValueError, match="cf_bearing_deg"):
        config.require_park_field(park, "cf_bearing_deg")


def test_park_air_density_with_filled_elevation():
    park = {"park": "Test Park", "elevation_ft": 100.0}
    rho = weather.park_air_density(park, 25.0, 20.0, 1013.25)
    assert 1.05 < rho < 1.25
    # Denser when colder.
    assert weather.park_air_density(park, 15.0, 10.0, 1013.25) > rho


def test_park_norm_density_uses_mean():
    park = {"park": "Test Park", "elevation_ft": 0.0}
    metars = weather.parse_metars([
        {"icaoId": "MDSD", "reportTime": "2026-12-21T01:00:00Z", "temp": 25.0,
         "dewp": 20.0, "altim": 1013.25, "wdir": 90, "wspd": 5},
        {"icaoId": "MDSD", "reportTime": "2026-12-21T02:00:00Z", "temp": 23.0,
         "dewp": 18.0, "altim": 1013.25, "wdir": 90, "wspd": 5},
    ])
    norm = weather.park_norm_density(park, metars)
    individual = [
        weather.density_from_live_metar(park, metars.iloc[i]) for i in range(2)
    ]
    assert norm == pytest.approx(sum(individual) / 2)


# --- expectation -----------------------------------------------------------

def test_expectation_baseline_and_air_adjustment():
    rows = []
    for i in range(30):
        rows.append({
            "pitcher_id": 1, "pitcher_name": "A", "pitch_type": "FF",
            "movement_in": 14.0 + (i % 3) * 0.1, "start_speed": 94.0,
            "extension": 6.5,
        })
    for _ in range(10):
        rows.append({
            "pitcher_id": 1, "pitcher_name": "A", "pitch_type": "SL",
            "movement_in": 8.0, "start_speed": 85.0, "extension": 6.4,
        })
    base = expectation.pitcher_baselines(pd.DataFrame(rows), min_pitches=25)
    assert len(base) == 1
    assert base.iloc[0]["pitch_type"] == "FF"
    assert base.iloc[0]["pitches"] == 30
    assert expectation.expected_movement(14.0, 3.0, coef=1.0) == pytest.approx(14.42)
    assert expectation.expected_movement(14.0, -3.0, coef=1.0) == pytest.approx(13.58)
    assert expectation.expected_movement(14.0, 3.0, coef=2.0) == pytest.approx(14.84)
    assert expectation.expected_velocity(94.0) == 94.0


# --- narration grounding and fallback --------------------------------------

FACTS = {
    "park": "Estadio Quisqueya",
    "temp_f": 82.0,
    "dair_pct": 3.5,
    "wind_mph": 7,
}


def test_grounding_check_pass_and_fail():
    ok = "It is 82 F at Estadio Quisqueya with air about 3.5% denser and 7 mph wind."
    assert narrate.check_grounding(ok, FACTS) is True
    assert narrate.ungrounded_numbers(ok, FACTS) == []

    bad = "It is 91 F with air 4.2% denser and 12 mph wind."
    assert narrate.check_grounding(bad, FACTS) is False
    assert set(narrate.ungrounded_numbers(bad, FACTS)) == {"91", "4.2", "12"}

    # Rounding to the input precision is allowed, extra invented decimals are not.
    assert narrate.check_grounding("Temperature is about 82 F.", FACTS)
    assert not narrate.check_grounding("Temperature is 82.37 F.", FACTS)
    # Numbers inside strings in the input count; explicit conversions count too.
    assert narrate.check_grounding("First pitch is 23:15 UTC.", {"start": "23:15 UTC"})
    assert narrate.check_grounding(
        "About 28 C.", {"temp_f": 82, "unit_conversions": {"temp_c": 28}}
    )
    assert not narrate.check_grounding("", FACTS)

    # Sign is ignored: a -1.5 input can be written as "about 1.5% thinner".
    negative = {"park": "Quisqueya", "dair_pct": -1.5}
    assert narrate.check_grounding("Air is about 1.5% thinner at Quisqueya.", negative)
    assert narrate.ungrounded_numbers("Air is about 1.5% thinner.", negative) == []
    # Spanish decimal comma is read as a decimal point, not two numbers.
    assert narrate.check_grounding("El aire es un 1,5% más delgado.", negative)
    assert narrate.ungrounded_numbers("El aire es un 1,5% más delgado.", negative) == []
    assert not narrate.check_grounding("El aire es un 2,5% más delgado.", negative)


class _FakeClient:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def test_narrate_grounded_model_output(tmp_path):
    content = json.dumps({
        "en": "Air is about 3.5% denser at Estadio Quisqueya, 82 F with 7 mph wind.",
        "es": "El aire está un 3.5% más denso, 82 F y viento de 7 mph.",
    })
    client = _FakeClient(content=content)
    out = narrate.narrate(FACTS, client=client, cache_dir=tmp_path, today=date(2026, 12, 23))
    assert out.path == "deepseek"
    assert "82" in out.en and "3.5" in out.es
    assert client.calls == 1

    # Identical input is served from the day's cache without another API call.
    again = narrate.narrate(FACTS, client=client, cache_dir=tmp_path,
                            today=date(2026, 12, 23))
    assert again.path == "cache"
    assert again.en == out.en
    assert client.calls == 1


def test_narrate_ungrounded_falls_back_to_template(tmp_path):
    content = json.dumps({
        "en": "Air is 47% denser and wind is 19 mph.",
        "es": "El aire es 47% más denso.",
    })
    client = _FakeClient(content=content)
    facts = {**FACTS, "park": "Estadio Cibao"}
    out = narrate.narrate(facts, client=client, cache_dir=tmp_path,
                          today=date(2026, 12, 23))
    assert out.path == "template"
    assert "Estadio Cibao" in out.en
    assert "Estadio Cibao" in out.es
    assert "3.5" in out.en
    # Template is deterministic.
    assert narrate.template_narration(facts)["en"] == out.en


def test_narrate_api_error_and_missing_client_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(narrate.time, "sleep", lambda seconds: None)
    client = _FakeClient(error=RuntimeError("boom"))
    facts = {**FACTS, "park": "Estadio Tetelo Vargas"}
    out = narrate.narrate(facts, client=client, cache_dir=tmp_path,
                          today=date(2026, 12, 23))
    assert out.path == "template"
    assert client.calls == narrate.MAX_RETRIES + 1

    facts2 = {**FACTS, "park": "Estadio Francisco Micheli"}
    out2 = narrate.narrate(facts2, use_api=False, cache_dir=tmp_path,
                           today=date(2026, 12, 23))
    assert out2.path == "template"
    assert out2.en and out2.es


def test_narrate_daily_call_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_DAILY_CALL_LIMIT", "0")
    facts = {**FACTS, "park": "Estadio Julián Javier"}
    client = _FakeClient(content=json.dumps({"en": "82 F.", "es": "82 F."}))
    out = narrate.narrate(facts, client=client, cache_dir=tmp_path,
                          today=date(2026, 12, 23))
    assert out.path == "template"
    assert client.calls == 0


def test_notify_dry_run_prints(capsys):
    sent = notify.send_message("hello", webhook_url="https://example.invalid", dry_run=True)
    assert sent is False
    assert "hello" in capsys.readouterr().out
    assert notify.webhook_payload("x", "https://hooks.slack.com/services/a") == {"text": "x"}
    assert notify.webhook_payload("x", "https://discord.com/api/webhooks/a") == {
        "content": "x"
    }
