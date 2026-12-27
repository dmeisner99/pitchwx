"""Offline tests for LIDOM Phase 1 (backfill and movement test)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lidom_backfill as backfill  # noqa: E402
import lidom_movement as movement  # noqa: E402
import lidom_pregame as pregame  # noqa: E402

from pitchwx.lidom import (
    expectation,
    narrate,
    statsapi,
)
from pitchwx.weather.density import density_from_metar  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "lidom_feed.json"


# --- schedule_range and filtering ------------------------------------------

def test_schedule_range_parsing_and_final_game_type_filter(monkeypatch):
    payload = {"dates": [{"date": "2026-12-20", "games": [
        {
            "gamePk": 1, "gameDate": "2026-12-20T23:15:00Z", "officialDate": "2026-12-20",
            "gameType": "R", "status": {"detailedState": "Final"},
            "venue": {"id": 3049, "name": "Quisqueya"},
            "teams": {"home": {"team": {"id": 10, "name": "Home"}},
                      "away": {"team": {"id": 20, "name": "Away"}}},
            "weather": {"condition": "Clear", "temp": "80", "wind": "5 mph"},
        },
        {
            "gamePk": 2, "gameDate": "2026-12-21T00:00:00Z",
            "gameType": "L", "status": {"detailedState": "Final"},
            "venue": {"id": 3051, "name": "Cibao"},
            "teams": {"home": {"team": {"id": 10, "name": "Home"}},
                      "away": {"team": {"id": 20, "name": "Away"}}},
        },
        {
            "gamePk": 3, "gameDate": "2026-12-21T01:00:00Z", "officialDate": "2026-12-21",
            "gameType": "R", "status": {"detailedState": "Scheduled"},
            "venue": {"id": 3049, "name": "Quisqueya"},
            "teams": {"home": {"team": {"id": 10, "name": "Home"}},
                      "away": {"team": {"id": 20, "name": "Away"}}},
        },
        {
            "gamePk": 4, "gameDate": "2026-12-21T02:00:00Z", "officialDate": "2026-12-21",
            "gameType": "W", "status": {"detailedState": "Final"},
            "venue": {"id": 3049, "name": "Quisqueya"},
            "teams": {"home": {}, "away": {}},
        },
        {
            # Rain-shortened official game.
            "gamePk": 5, "gameDate": "2026-12-21T03:00:00Z", "officialDate": "2026-12-21",
            "gameType": "R", "status": {"detailedState": "Completed Early"},
            "venue": {"id": 3054, "name": "Tetelo Vargas"},
            "teams": {"home": {}, "away": {}},
        },
        {
            # Postponed games are skipped.
            "gamePk": 6, "gameDate": "2026-12-21T04:00:00Z", "officialDate": "2026-12-21",
            "gameType": "R", "status": {"detailedState": "Postponed"},
            "venue": {"id": 3054, "name": "Tetelo Vargas"},
            "teams": {"home": {}, "away": {}},
        },
        {
            # Same suspended game listed again on its resumption date.
            "gamePk": 1, "gameDate": "2026-12-22T23:15:00Z", "officialDate": "2026-12-22",
            "gameType": "R", "status": {"detailedState": "Final"},
            "venue": {"id": 3049, "name": "Quisqueya"},
            "teams": {"home": {"team": {"id": 10, "name": "Home"}},
                      "away": {"team": {"id": 20, "name": "Away"}}},
        },
    ]}]}
    seen = {}

    def fake_get_json(url, params=None, timeout=60):
        seen.update(params)
        return payload

    monkeypatch.setattr(statsapi, "_get_json", fake_get_json)
    schedule = statsapi.schedule_range(date(2026, 10, 1), date(2026, 12, 21))
    assert seen["sportId"] == 17
    assert seen["leagueId"] == 131
    assert seen["startDate"] == "2026-10-01"
    assert seen["endDate"] == "2026-12-21"
    assert seen["gameType"] == "R,L"
    assert "probablePitcher" in seen["hydrate"]
    assert list(schedule["game_pk"]) == [1, 2, 3, 4, 5, 6, 1]
    # Missing officialDate falls back to the schedule day's date.
    assert schedule.loc[schedule.game_pk == 2, "official_date"].iloc[0] == "2026-12-20"

    final = backfill.filter_final_games(schedule)
    assert list(final["game_pk"]) == [1, 2, 5]
    assert set(final["game_type"]) == {"R", "L"}
    assert final.loc[final.game_pk == 5, "status"].iloc[0] == "Completed Early"
    assert final["game_pk"].is_unique


# --- resume and raw feed storage -------------------------------------------

def test_existing_raw_feed_is_not_refetched(tmp_path):
    raw_dir = tmp_path / "raw"
    feed = {"gameData": {"game": {"pk": 777}}, "liveData": {}}
    path = backfill.save_raw_feed(777, feed, raw_dir)
    assert path.name == "777.json.gz"
    assert path.exists()

    def forbidden_fetcher(pk):
        raise AssertionError("network fetch should be skipped for an existing raw file")

    got = backfill.get_game_feed(777, raw_dir, fetcher=forbidden_fetcher)
    assert got == feed

    def fresh_fetcher(pk):
        return {"gameData": {"game": {"pk": pk, "fresh": True}}, "liveData": {}}

    refreshed = backfill.get_game_feed(
        777, raw_dir, refetch=True, fetcher=fresh_fetcher
    )
    assert refreshed["gameData"]["game"]["fresh"] is True
    assert backfill.load_raw_feed(777, raw_dir)["gameData"]["game"]["fresh"] is True


# --- historical METAR cache ------------------------------------------------

def test_weather_cache_fetches_only_missing_days(tmp_path):
    cache_dir = tmp_path / "metars"
    cache_dir.mkdir()
    existing = pd.DataFrame({
        "station": ["MDJB"] * 3,
        "valid": pd.to_datetime(
            ["2026-10-01T12:00Z", "2026-10-02T12:00Z", "2026-10-03T12:00Z"], utc=True
        ),
        "tmpf": [80.0, 81.0, 82.0], "dwpf": [70.0, 70.0, 70.0],
        "alti": [29.9, 29.9, 29.9], "drct": [90, 90, 90],
        "sknt": [5, 5, 5], "gust": [np.nan] * 3,
    })
    existing.to_parquet(cache_dir / "MDJB_2026.parquet", index=False)
    calls = []

    def fake_fetch(station, start, end):
        calls.append((station, start, end))
        days = pd.date_range(start, end, freq="D", tz="UTC") + pd.Timedelta(hours=12)
        return pd.DataFrame({
            "station": station, "valid": days, "tmpf": 83.0, "dwpf": 71.0,
            "alti": 29.85, "drct": 100, "sknt": 6, "gust": np.nan,
        })

    out = backfill.update_weather_cache(
        "MDJB", 2026, cache_dir, date(2026, 10, 1), date(2026, 10, 5), fetcher=fake_fetch
    )
    # Last two cached days (Oct 2-3) are refetched along with the missing days (Oct 4-5).
    assert calls == [("MDJB", date(2026, 10, 2), date(2026, 10, 5))]
    assert out["valid"].dt.date.nunique() == 5
    assert (cache_dir / "MDJB_2026.parquet").exists()
    # Refetched rows replace old rows at the same timestamp.
    assert out.loc[out["valid"].dt.date == date(2026, 10, 2), "tmpf"].iloc[0] == 83.0

    calls.clear()
    refreshed = backfill.update_weather_cache(
        "MDJB", 2026, cache_dir, date(2026, 10, 1), date(2026, 10, 2),
        refresh=True, fetcher=fake_fetch,
    )
    assert calls == [("MDJB", date(2026, 10, 1), date(2026, 10, 2))]
    assert refreshed["valid"].dt.date.nunique() == 2


# --- weather matching and elevation ----------------------------------------

def _metars(station, rows):
    df = pd.DataFrame(rows)
    return df


PARK = {
    "venue_id": 3049, "park": "Estadio Quisqueya", "station": "MDJB",
    "backup_station": "MDSD", "elevation_ft": np.nan,
}


def test_match_weather_nearest_complete_report_primary():
    metars = {
        "MDJB": _metars("MDJB", [
            {"valid": pd.Timestamp("2026-12-20T20:00Z"), "tmpf": 78.0,
             "dwpf": 68.0, "alti": 29.9},  # 2h before first pitch
            {"valid": pd.Timestamp("2026-12-20T21:00Z"), "tmpf": 79.0,
             "dwpf": 69.0, "alti": 29.9},
            {"valid": pd.Timestamp("2026-12-20T21:30Z"), "tmpf": 80.0,
             "dwpf": 70.0, "alti": 29.90},
            {"valid": pd.Timestamp("2026-12-20T21:55Z"), "tmpf": 81.0,
             "dwpf": np.nan, "alti": 29.9},  # incomplete, ignored
        ]),
    }
    air = backfill.match_game_weather(
        PARK, pd.Timestamp("2026-12-20T22:00Z"), metars, elevation_ft=100.0
    )
    assert air["air_source"] == "primary"
    assert air["station"] == "MDJB"
    assert air["metar_time_utc"] == pd.Timestamp("2026-12-20T21:30Z")
    assert air["temp_f"] == 80.0
    assert air["dewpoint_f"] == 70.0
    assert air["altimeter_inhg"] == 29.90
    expected_rho = density_from_metar(80.0, 70.0, 29.90, 100.0)
    assert float(air["rho"]) == pytest.approx(float(expected_rho))


def test_match_weather_backup_and_none():
    when = pd.Timestamp("2026-12-20T22:00Z")
    backup_report = {
        "valid": pd.Timestamp("2026-12-20T21:50Z"), "tmpf": 79.0,
        "dwpf": 69.0, "alti": 29.88,
    }
    # Primary has only an old report and an incomplete one.
    metars = {
        "MDJB": pd.DataFrame([
            {"valid": pd.Timestamp("2026-12-20T19:00Z"), "tmpf": 77.0,
             "dwpf": 67.0, "alti": 29.9},
            {"valid": pd.Timestamp("2026-12-20T21:55Z"), "tmpf": 80.0,
             "dwpf": np.nan, "alti": 29.9},
        ]),
        "MDSD": pd.DataFrame([backup_report]),
    }
    air = backfill.match_game_weather(PARK, when, metars, elevation_ft=100.0)
    assert air["air_source"] == "backup"
    assert air["station"] == "MDSD"
    assert air["metar_time_utc"] == pd.Timestamp("2026-12-20T21:50Z")

    none = backfill.match_game_weather(PARK, when, {}, elevation_ft=100.0)
    assert none["air_source"] == "none"
    assert none["station"] is None
    assert math.isnan(float(none["rho"]))
    assert math.isnan(float(none["temp_f"]))
    assert pd.isna(none["metar_time_utc"])


def test_elevation_falls_back_to_station_and_warns_once(caplog):
    import logging

    caplog.set_level(logging.WARNING, logger=backfill.__name__)
    warned: set[str] = set()
    elevations = {"MDJB": 98.43, "MDSD": 59.06}
    elev, source = backfill.resolve_park_elevation(PARK, elevations, warned)
    assert elev == pytest.approx(98.43)
    assert source == "station"
    # Same park again: no second warning.
    elev2, source2 = backfill.resolve_park_elevation(PARK, elevations, warned)
    assert elev2 == pytest.approx(98.43)
    assert source2 == "station"
    warnings = [r.message for r in caplog.records if "blank elevation_ft" in r.message]
    assert len(warnings) == 1

    filled = {**PARK, "elevation_ft": 123.0}
    elev3, source3 = backfill.resolve_park_elevation(filled, elevations, warned)
    assert elev3 == 123.0
    assert source3 == "park"


def test_dair_pct_zero_on_average_within_parks_and_thin_norm():
    rows = []
    for i in range(12):
        rows.append({"game_pk": i, "venue_id": 3049, "rho": 1.20 + i * 0.002})
    for i in range(3):
        rows.append({"game_pk": 100 + i, "venue_id": 3051, "rho": 1.18 + i * 0.003})
    games = pd.DataFrame(rows)
    out = backfill.compute_dair_pct(games)
    for _, group in out.groupby("venue_id"):
        assert group["dair_pct"].mean() == pytest.approx(0.0, abs=1e-9)
    assert not bool(out.loc[out.venue_id == 3049, "thin_norm"].iloc[0])
    assert bool(out.loc[out.venue_id == 3051, "thin_norm"].iloc[0])


def test_station_elevations_fallback_and_cache(tmp_path):
    # Without a cache or network, fallback metres convert to feet.
    cache = tmp_path / "station_elevations.json"
    cache.write_text(json.dumps({"MDJB": 98.43}), encoding="utf-8")
    elevations = backfill.load_station_elevations(tmp_path)
    assert elevations["MDJB"] == pytest.approx(98.43)
    assert elevations["MDST"] == pytest.approx(173.2 * backfill.M_TO_FT)


def test_backfill_run_writes_parquet_outputs(tmp_path, monkeypatch):
    feed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    schedule = pd.DataFrame([{
        "game_pk": 999001, "official_date": "2026-12-20",
        "start_utc": pd.Timestamp("2026-12-20T23:15:00Z"),
        "venue_id": 3049, "home_team": "Tigres", "away_team": "Leones",
        "game_type": "R", "status": "Final", "weather_temp_f": 82.0,
        "weather_wind": "7 mph, Out To LF", "weather_condition": "Clear",
    }])
    monkeypatch.setattr(backfill.statsapi, "schedule_range",
                        lambda start, end: schedule)
    (tmp_path / "station_elevations.json").write_text(
        json.dumps({"MDJB": 100.0, "MDSD": 60.0, "MDST": 570.0, "MDLR": 220.0,
                    "MDCY": 30.0}),
        encoding="utf-8",
    )
    metar_calls = []

    def fake_metars(station, start, end):
        metar_calls.append((station, start, end))
        return pd.DataFrame({
            "station": [station],
            "valid": pd.to_datetime(["2026-12-20T23:00:00Z"], utc=True),
            "tmpf": [80.0], "dwpf": [70.0], "alti": [29.9],
            "drct": [90], "sknt": [5], "gust": [np.nan],
        })

    pitches_df, games_df, game_air_df = backfill.run_backfill(
        2026, start=date(2026, 12, 20), end=date(2026, 12, 20), out=tmp_path,
        fetcher=lambda pk: feed, metar_fetcher=fake_metars, station_pause=0,
    )
    assert len(pitches_df) == 4
    assert set(pitches_df["season"]) == {2026}
    assert set(pitches_df["air_segment"]) == {0}
    assert list(games_df["game_pk"]) == [999001]
    assert list(game_air_df["game_pk"]) == [999001]
    row = game_air_df.iloc[0]
    assert row["air_source"] == "primary"
    assert row["station"] == "MDJB"
    # The real park table now has elevations; the station fallback is tested above.
    assert row["elevation_source"] == "park"
    assert row["elevation_ft"] == pytest.approx(167.0)
    assert "dair_pct" in game_air_df.columns
    assert bool(row["thin_norm"])
    assert (tmp_path / "raw" / "999001.json.gz").exists()
    assert (tmp_path / "lidom_pitches_2026.parquet").exists()
    assert (tmp_path / "lidom_games_2026.parquet").exists()
    assert (tmp_path / "lidom_game_air_2026.parquet").exists()
    # All five park stations were cached from October 1 through the game date.
    assert len(metar_calls) == 5
    assert metar_calls[0][1] == date(2026, 10, 1)


# --- movement regression on synthetic pitches ------------------------------

def _write_synthetic_movement_season(out_dir: Path, slope: float = 1.0) -> None:
    rng = np.random.default_rng(5)
    venues = [3049, 3051, 3054, 3055, 3057]
    game_rows = []
    pitch_rows = []
    game_pk = 1
    baselines = {
        (1, "FF"): 14.0, (1, "SL"): 8.0,
        (2, "FF"): 12.5, (2, "SL"): 7.5,
        (3, "FF"): 13.0, (3, "SL"): 8.5,
    }
    for venue in venues:
        dairs = rng.normal(0.0, 1.5, size=14)
        dairs = dairs - dairs.mean()
        for dair in dairs:
            dair = float(dair)
            rho = 1.20 * (1.0 + dair / 100.0)
            game_rows.append({
                "game_pk": game_pk,
                "air_segment": 0,
                "venue_id": venue,
                "rho": rho,
                "dair_pct": dair,
                "temp_f": 80.0 - 2.0 * dair + rng.normal(0, 0.3),
                "dewpoint_f": 72.0 - 1.0 * dair,
                "altimeter_inhg": 29.95,
                "elevation_ft": 100.0,
            })
            for pitcher_id in (1, 2, 3):
                for pitch_type in ("FF", "SL"):
                    for _ in range(2):
                        baseline = baselines[(pitcher_id, pitch_type)]
                        move = baseline * math.exp(
                            slope * 0.01 * dair + rng.normal(0, 0.01)
                        )
                        pitch_rows.append({
                            "game_pk": game_pk,
                            "air_segment": 0,
                            "pitcher_id": pitcher_id,
                            "pitcher_name": f"Pitcher {pitcher_id}",
                            "pitch_type": pitch_type,
                            "movement_in": move,
                            "start_speed": 93.0 - pitcher_id + rng.normal(0, 0.5),
                            "stand": rng.choice(["R", "L"]),
                            "p_throws": "R" if pitcher_id != 2 else "L",
                            "balls": int(rng.integers(0, 4)),
                            "strikes": int(rng.integers(0, 3)),
                        })
            game_pk += 1
    pd.DataFrame(pitch_rows).to_parquet(
        out_dir / "lidom_pitches_2026.parquet", index=False
    )
    pd.DataFrame(game_rows).to_parquet(
        out_dir / "lidom_game_air_2026.parquet", index=False
    )


def test_movement_recovers_known_density_slope(tmp_path):
    _write_synthetic_movement_season(tmp_path, slope=1.0)
    results = movement.analyze(2026, tmp_path, min_pitches=25)
    assert results["n_games"] == 70
    assert results["n_pitches"] > 500
    assert results["coef"] == pytest.approx(1.0, abs=0.25)
    assert results["coef"] - 1.96 * results["se"] <= 1.0 <= results["coef"] + 1.96 * results["se"]
    assert results["sd_dair_pct_within_parks"] > 0.5
    assert results["velocity_coef"] is not None
    text = movement.format_report(results)
    assert "LIDOM 2026 movement test" in text
    assert "MLB 2022-2026" in text
    assert "SD of dair_pct within parks" in text

    _, written = movement.run_movement(2026, tmp_path, min_pitches=25)
    assert (tmp_path / "lidom_movement_2026.txt").exists()
    assert written == (tmp_path / "lidom_movement_2026.txt").read_text(
        encoding="utf-8"
    ).strip()


# --- suspended games, retries and sample cleaning ---------------------------

def test_assign_air_segments_splits_suspended_games():
    pitches = pd.DataFrame({
        "game_pk": [1, 1, 1, 1, 2, 2],
        "start_time_utc": pd.to_datetime([
            "2026-12-20T23:15:00Z", "2026-12-20T23:20:00Z",
            "2026-12-21T00:15:00Z", "2026-12-21T00:50:00Z",
            "2026-12-20T23:15:00Z", "2026-12-20T23:25:00Z",
        ], utc=True),
    })
    out = backfill.assign_air_segments(pitches)
    # Game 1 has a 2h55m gap from 23:20 to 00:15: still segment 0.
    assert list(out.loc[out.game_pk == 1, "air_segment"]) == [0, 0, 0, 0]
    assert list(out.loc[out.game_pk == 2, "air_segment"]) == [0, 0]

    pitches2 = pitches.copy()
    pitches2.loc[2, "start_time_utc"] = pd.Timestamp("2026-12-22T23:00:00Z")
    pitches2.loc[3, "start_time_utc"] = pd.Timestamp("2026-12-22T23:30:00Z")
    out2 = backfill.assign_air_segments(pitches2)
    assert list(out2.loc[out2.game_pk == 1, "air_segment"]) == [0, 0, 1, 1]

    games = pd.DataFrame([
        {"game_pk": 1, "venue_id": 3049, "start_utc": pd.Timestamp("2026-12-20T23:15Z")},
        {"game_pk": 2, "venue_id": 3049, "start_utc": pd.Timestamp("2026-12-20T23:15Z")},
    ])
    rows = backfill.build_game_air_rows(games, out2)
    assert list(zip(rows["game_pk"], rows["air_segment"], strict=True)) == [
        (1, 0), (1, 1), (2, 0)
    ]
    assert rows.loc[rows.air_segment == 1, "first_pitch_utc"].iloc[0] == pd.Timestamp(
        "2026-12-22T23:00:00Z"
    )


def test_iem_retries_and_fails_clearly():
    import requests

    calls = []
    sleeps = []

    def flaky(station, start, end):
        calls.append((station, start, end))
        if len(calls) < 3:
            raise requests.exceptions.HTTPError(
                response=type("R", (), {"status_code": 429})()
            )
        return pd.DataFrame({"ok": [1]})

    out = backfill.fetch_metars_with_retry(
        "MDJB", date(2026, 10, 1), date(2026, 10, 2),
        fetcher=flaky, sleep=sleeps.append,
    )
    assert len(out) == 1
    assert len(calls) == 3
    assert sleeps == [10, 30]

    calls.clear()
    sleeps.clear()

    def always_down(station, start, end):
        raise requests.exceptions.ConnectionError("reset")

    with pytest.raises(RuntimeError, match="IEM METAR fetch failed for station MDJB"):
        backfill.fetch_metars_with_retry(
            "MDJB", date(2026, 10, 1), date(2026, 10, 2),
            fetcher=always_down, sleep=sleeps.append,
        )
    assert sleeps == [10, 30, 90]
    assert len(calls) == 0


def test_movement_sample_drops_impossible_counts_and_joins_segments():
    rows = []
    for i in range(30):
        rows.append({
            "game_pk": 1, "air_segment": i % 2, "pitcher_id": 1,
            "pitcher_name": "A", "pitch_type": "FF", "movement_in": 14.0,
            "start_speed": 94.0, "stand": "R", "p_throws": "R",
            "balls": 1, "strikes": 3,  # impossible, should be dropped
        })
    clean = pd.DataFrame([{
        "game_pk": 1, "air_segment": 0, "pitcher_id": 1, "pitcher_name": "A",
        "pitch_type": "FF", "movement_in": 14.0, "start_speed": 94.0,
        "stand": "R", "p_throws": "R", "balls": 4, "strikes": 2,
    }])
    pitches = pd.concat([pd.DataFrame(rows), clean], ignore_index=True)
    air = pd.DataFrame([
        {"game_pk": 1, "air_segment": 0, "venue_id": 3049, "dair_pct": -1.0,
         "rho": 1.188, "temp_f": 80.0, "dewpoint_f": 70.0,
         "altimeter_inhg": 29.9, "elevation_ft": 100.0},
        {"game_pk": 1, "air_segment": 1, "venue_id": 3049, "dair_pct": 1.0,
         "rho": 1.212, "temp_f": 78.0, "dewpoint_f": 68.0,
         "altimeter_inhg": 29.9, "elevation_ft": 100.0},
    ])
    sample, controls = movement.build_sample(pitches, air, min_pitches=1)
    assert sample.empty  # all rows had impossible counts

    ok = pd.concat([clean.assign(strikes=2, balls=1)], ignore_index=True)
    sample2, controls2 = movement.build_sample(ok, air, min_pitches=1)
    assert len(sample2) == 1
    assert sample2.iloc[0]["dair_pct"] == pytest.approx(-1.0)
    assert "same_side" in controls2


def test_fit_ignores_degenerate_control_warnings():
    import warnings

    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "game_pk": np.repeat(np.arange(10), 20),
        "fe": np.tile(np.repeat(np.arange(5), 4), 10),
        "y": rng.normal(size=200),
        "x": rng.normal(size=200),
        "degenerate": 1.0,
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = movement.fit(df, "y", ["x"], ["degenerate"], "fe")
    assert list(out["term"]) == ["x"]
    assert np.all(np.isfinite(out["se"]))


class FakeDay:
    """A clock, a schedule and a message log for testing the waiting job."""

    def __init__(self, monkeypatch, now, starts):
        self.now = pd.Timestamp(now).to_pydatetime()
        self.schedule = pd.DataFrame([
            {"game_pk": pk, "start_utc": pd.Timestamp(start), "status": "Scheduled",
             "venue_id": 3049} for pk, start in starts.items()])
        self.sent = []
        self.failures = 0
        monkeypatch.setattr(pregame.statsapi, "schedule", lambda day: self.schedule.copy())

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def send(self, games, now):
        if self.failures:
            self.failures -= 1
            return set()
        for pk in games["game_pk"]:
            self.sent.append((int(pk), now.strftime("%H:%M")))
        return {int(pk) for pk in games["game_pk"]}

    def run(self, path, hours=5.25):
        return pregame.watch(date(2026, 12, 27), path, timedelta(hours=hours), self.send,
                             clock=lambda: self.now, sleep=self.sleep)


SUNDAY = {1: "2026-12-27T21:00:00Z", 2: "2026-12-27T23:30:00Z"}


@pytest.mark.parametrize("started", ["2026-12-27T17:15:00Z", "2026-12-27T19:00:00Z"])
def test_watch_reports_each_game_80_minutes_before_it_starts(monkeypatch, tmp_path, started):
    day = FakeDay(monkeypatch, started, SUNDAY)
    assert day.run(tmp_path / "sent.json") == "done"
    assert day.sent == [(1, "19:40"), (2, "22:10")]


def test_watch_that_starts_late_reports_at_once_and_skips_started_games(monkeypatch, tmp_path):
    day = FakeDay(monkeypatch, "2026-12-27T20:30:00Z", SUNDAY)
    day.run(tmp_path / "sent.json")
    assert day.sent == [(1, "20:30"), (2, "22:10")]
    late = FakeDay(monkeypatch, "2026-12-27T21:26:00Z", SUNDAY)
    late.run(tmp_path / "other.json")
    assert late.sent == [(2, "22:10")]


def test_watch_never_sends_a_game_twice(monkeypatch, tmp_path):
    first = FakeDay(monkeypatch, "2026-12-27T19:00:00Z", SUNDAY)
    first.run(tmp_path / "sent.json")
    again = FakeDay(monkeypatch, "2026-12-27T20:10:00Z", SUNDAY)
    assert again.run(tmp_path / "sent.json") == "done"
    assert again.sent == []
    # Yesterday's file must not hide today's games.
    assert pregame.read_sent(tmp_path / "sent.json", date(2026, 12, 28)) == set()


def test_watch_hands_over_before_the_job_limit_and_the_next_run_finishes(monkeypatch, tmp_path):
    day = FakeDay(monkeypatch, "2026-12-27T10:17:00Z", SUNDAY)
    assert day.run(tmp_path / "sent.json") == "handoff"
    day.now = pd.Timestamp("2026-12-27T15:30:00Z").to_pydatetime()
    assert day.run(tmp_path / "sent.json") == "handoff"  # game 2 is due after this job ends
    assert day.sent == [(1, "19:40")]
    assert day.run(tmp_path / "sent.json") == "done"
    assert day.sent == [(1, "19:40"), (2, "22:10")]


def test_watch_retries_and_follows_schedule_changes(monkeypatch, tmp_path):
    day = FakeDay(monkeypatch, "2026-12-27T19:00:00Z", SUNDAY)
    day.failures = 2
    day.schedule.loc[1, "status"] = "Postponed"
    assert day.run(tmp_path / "sent.json") == "done"
    assert day.sent == [(1, "19:50")]


def test_watch_waits_out_a_schedule_outage(monkeypatch, tmp_path):
    day = FakeDay(monkeypatch, "2026-12-27T19:00:00Z", SUNDAY)
    answers = [requests.ConnectionError("down")]

    def schedule(_):
        if answers:
            raise answers.pop()
        return day.schedule.copy()

    monkeypatch.setattr(pregame.statsapi, "schedule", schedule)
    assert day.run(tmp_path / "sent.json") == "done"
    assert [pk for pk, _ in day.sent] == [1, 2]


def test_webhook_errors_are_logged_without_the_address(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.slack.com/services/SECRET")
    monkeypatch.setattr(pregame.weather, "fetch_live_metars", lambda stations: pd.DataFrame())
    monkeypatch.setattr(pregame, "resolve_live_air", lambda *a: {})
    monkeypatch.setattr(pregame, "build_report_facts", lambda *a: {"park": "Synthetic"})

    def broken(*args, **kwargs):
        raise requests.HTTPError("403 for url: https://hooks.slack.com/services/SECRET")

    monkeypatch.setattr(pregame.notify, "send_message", broken)
    games = pd.DataFrame([{"game_pk": 1, "venue_id": 3049, "status": "Scheduled"}])
    sent = pregame.send_reports(games, date(2026, 12, 27), 2026, tmp_path,
                                pd.Timestamp("2026-12-27T19:40:00Z").to_pydatetime())
    assert sent == set()
    assert "HTTPError" in caplog.text and "SECRET" not in caplog.text


def test_pregame_workflow_waits_and_hands_over():
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "lidom_pregame.yml"
    text = path.read_text(encoding="utf-8")
    assert "--watch" in text and "handoff == 'true'" in text
    assert "timeout-minutes: 345" in text  # GitHub stops jobs at 6 hours
    # The public log prints env values, so starters must come from the event file instead.
    assert "STARTERS: ${{" not in text
    assert text.count(".inputs.starters") == 2


def test_air_neutral_baseline_recovers_neutral_movement():
    rows = []
    neutral = 14.0
    for dair in (-4.0, 0.0, 3.0):
        for _ in range(30):
            rows.append({
                "pitcher_id": 1, "pitcher_name": "Synthetic",
                "pitch_type": "FF", "movement_in": neutral * (1.0 + 0.01 * dair),
                "start_speed": 94.0, "dair_pct": dair,
            })
    base = expectation.pitcher_baselines(pd.DataFrame(rows), min_pitches=25, coef=1.0)
    assert base.iloc[0]["baseline_movement_in"] == pytest.approx(neutral, rel=1e-6)

    plain = pd.DataFrame({
        "pitcher_id": [1] * 30, "pitcher_name": ["Synthetic"] * 30,
        "pitch_type": ["FF"] * 30, "movement_in": [12.0] * 15 + [16.0] * 15,
        "start_speed": [94.0] * 30,
    })
    plain_base = expectation.pitcher_baselines(plain, min_pitches=25)
    assert plain_base.iloc[0]["baseline_movement_in"] == pytest.approx(14.0)


def test_pregame_report_facts_wind_and_mlb_context():
    park = pd.Series({
        "venue_id": 3049, "park": "Synthetic Park",
        "cf_bearing_deg": 40.0, "elevation_ft": 167.0,
    })
    game = pd.Series({
        "start_utc": pd.Timestamp("2026-12-27T21:00:00Z"),
        "home_probable_pitcher_id": 1,
        "home_probable_pitcher": "Home Starter",
        "away_probable_pitcher_id": np.nan,
        "away_probable_pitcher": np.nan,
    })
    live = {
        "station": "MDJB", "report_time_utc": "2026-12-27T20:45:00Z",
        "temp_f": 80.0, "dewpoint_f": 70.0, "altimeter_inhg": 29.9,
        "rho": 1.18, "elevation_source": "park",
        "wind_from_deg": 90.0, "wind_speed_kt": 10.0,
    }
    baselines = pd.DataFrame([{
        "pitcher_id": 1, "pitcher_name": "Home Starter", "pitch_type": "FF",
        "pitches": 30, "baseline_movement_in": 14.0,
        "baseline_speed_mph": 94.0,
    }])
    facts = pregame.build_report_facts(
        game, live, park, 1.20, 12, False, baselines, 1.0
    )
    assert facts["dair_pct"] == pytest.approx(-1.7)
    assert facts["wind"]["field_relative_available"]
    assert "mlb_context" in facts
    assert facts["starters"][0]["pitch_lines"][0]["pitch_type"] == "Four-seam"
    assert facts["starters"][1]["status"] == "probable starter not announced"

    park_no_bearing = park.copy()
    park_no_bearing["cf_bearing_deg"] = np.nan
    wind = pregame.build_wind(park_no_bearing, live)
    assert not wind["field_relative_available"]
    assert "cf_bearing_deg" in wind["note"]

    park_no_elevation = park.copy()
    park_no_elevation["elevation_ft"] = np.nan
    live_station = {**live, "elevation_source": "station"}
    facts_station = pregame.build_report_facts(
        game, live_station, park_no_elevation, 1.20, 4, True, pd.DataFrame(), 1.0
    )
    assert "mlb_context" not in facts_station
    assert facts_station["thin_norm"]


def test_pregame_public_logs_no_report_text(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    schedule = pd.DataFrame([{
        "game_pk": 123,
        "start_utc": pd.Timestamp("2026-12-27T21:00:00Z"),
        "venue_id": 3049,
        "status": "Scheduled",
        "home_probable_pitcher": "Confidential Pitcher Name",
    }])
    monkeypatch.setattr(pregame.statsapi, "schedule", lambda day: schedule)
    monkeypatch.setattr(pregame, "open_games", lambda schedule, sent, now: schedule.iloc[0:0])
    assert pregame.main(["--date", "2026-12-27", "--data", "/tmp"]) == 0
    output = capsys.readouterr().out
    assert "games selected: 0" in output
    assert "Confidential Pitcher Name" not in output
    assert "EN:" not in output


def _git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def _store(command, url, folder, **env):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        ["bash", str(root / "scripts" / "lidom_data_store.sh"), command],
        env={**os.environ, "DATA_URL": str(url), "PITCHWX_DATA_DIR": str(folder), **env},
        capture_output=True, text=True)


@pytest.fixture
def data_repo(tmp_path):
    """A data repository whose main branch already holds other data."""
    bare, work = tmp_path / "data.git", tmp_path / "work"
    _git("init", "-q", "--bare", "-b", "main", str(bare))
    _git("init", "-q", "-b", "main", str(work))
    (work / "raw").mkdir()
    (work / "raw" / "mlb.txt").write_text("existing data")
    _git("add", "-A", cwd=work)
    _git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x", cwd=work)
    _git("push", "-q", str(bare), "main", cwd=work)
    return bare


def test_data_store_never_touches_the_main_branch(tmp_path, data_repo):
    before = _git("rev-parse", "main", cwd=data_repo)
    folder = tmp_path / "data_private"
    empty = _store("restore", data_repo, folder)
    assert empty.returncode == 0 and "starting empty" in empty.stdout
    for night in ("one", "two"):
        (folder / f"{night}.txt").write_text(night)
        assert _store("save", data_repo, folder).returncode == 0
    assert _git("rev-parse", "main", cwd=data_repo) == before
    assert _git("rev-list", "--count", "lidom-data", cwd=data_repo) == "1"
    copy = tmp_path / "copy"
    assert _store("restore", data_repo, copy).returncode == 0
    assert sorted(p.name for p in copy.iterdir()) == ["one.txt", "two.txt"]


def test_data_store_refuses_main_and_fails_on_a_bad_address(tmp_path, data_repo):
    folder = tmp_path / "data_private"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    refused = _store("save", data_repo, folder, DATA_BRANCH="main")
    assert refused.returncode != 0 and "Refusing" in refused.stderr
    assert _store("restore", tmp_path / "missing.git", folder).returncode != 0


def test_workflows_only_reach_the_data_repo_through_the_store_script():
    folder = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    for name in ("lidom_backfill.yml", "lidom_pregame.yml"):
        text = (folder / name).read_text(encoding="utf-8")
        assert "lidom_data_store.sh restore" in text
        assert "git push" not in text and "git clone" not in text
    assert "lidom_data_store.sh save" not in (folder / "lidom_pregame.yml").read_text("utf-8")


def test_pregame_template_reads_as_sentences():
    facts = {
        "park": "Synthetic Park", "local_time": "5:00 PM", "temp_f": 80.0,
        "dair_pct": -1.7, "movement_change_pct": -1.7,
        "wind": {"speed_mph": 6.9, "out_mph": -6.9, "cross_mph": 0.4},
        "starters": [{"side": "home", "probable_pitcher_name": None, "pitch_lines": []}],
    }
    text = narrate.template_narration(facts)
    for language in ("en", "es"):
        assert "{" not in text[language] and "None" not in text[language]
        assert narrate.check_grounding(text[language], facts)
    assert "1.7% thinner" in text["en"] and "1.7% less" in text["en"]
    assert "in from center field" in text["en"]
    assert "Starters are not announced." in text["en"]


@pytest.mark.parametrize("out, cross, words", [
    (8.0, 0.0, "out to center"), (6.0, 6.0, "out to right"), (6.0, -6.0, "out to left"),
    (0.5, 8.0, "toward right"), (-6.0, 6.0, "in from left"), (-6.0, -6.0, "in from right"),
])
def test_wind_words(out, cross, words):
    wind = {"speed_mph": round(float(np.hypot(out, cross)), 1),
            "out_mph": out, "cross_mph": cross}
    assert words in narrate.wind_words(wind)[0]


def test_starters_typed_by_hand_match_teams_and_names():
    schedule = pd.DataFrame([{
        "game_pk": 1, "home_team": "Estrellas Orientales", "away_team": "Águilas Cibaeñas",
        "home_probable_pitcher": None, "home_probable_pitcher_id": None,
        "away_probable_pitcher": None, "away_probable_pitcher_id": None,
    }])
    baselines = pd.DataFrame([{
        "pitcher_id": 7, "pitcher_name": "Luis Peña", "pitch_type": "FF", "pitches": 40,
        "baseline_movement_in": 15.0, "baseline_speed_mph": 95.0,
    }])
    out = pregame.apply_starters(schedule, "aguilas=Luis Pena; Estrellas=New Arm", baselines)
    facts = pregame.starter_facts(out.iloc[0], baselines, 2.0, 1.0)
    home, away = facts
    assert away["pitch_lines"][0]["expected_movement_in"] == pytest.approx(15.3)
    assert home["status"] == "no LIDOM baseline yet"
    with pytest.raises(SystemExit):
        pregame.apply_starters(schedule, "Licey=Somebody", baselines)


def test_season_baselines_use_one_density_for_every_park(tmp_path):
    # Same pitcher, same true movement, two parks whose air differs by 2%.
    pd.DataFrame([{
        "game_pk": g, "air_segment": 0, "pitcher_id": 1, "pitcher_name": "Synthetic",
        "pitch_type": "FF", "movement_in": 15.0 * rho / 1.15, "start_speed": 94.0,
    } for g, rho in ((1, 1.1385), (2, 1.1615)) for _ in range(20)]).to_parquet(
        tmp_path / "lidom_pitches_2026.parquet")
    pd.DataFrame({"game_pk": [1, 2], "air_segment": [0, 0], "rho": [1.1385, 1.1615],
                  "dair_pct": [0.0, 0.0]}).to_parquet(
        tmp_path / "lidom_game_air_2026.parquet")
    base = expectation.load_season_baselines(2026, tmp_path, coef=1.0)
    assert base.attrs["ref_rho"] == pytest.approx(1.15)
    assert base.iloc[0]["baseline_movement_in"] == pytest.approx(15.0)


def test_data_store_ignores_the_checkouts_own_git_settings(tmp_path, data_repo):
    # In Actions the script starts inside the pitchwx checkout, whose git config sends that
    # repository's credentials to github.com. Those must not reach the data repository.
    checkout, folder = tmp_path / "checkout", tmp_path / "data_private"
    _git("init", "-q", str(checkout))
    _git("config", f"url.{tmp_path / 'wrong.git'}.insteadOf", str(data_repo), cwd=checkout)
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    script = Path(__file__).resolve().parents[1] / "scripts" / "lidom_data_store.sh"
    for command in ("save", "restore"):
        done = subprocess.run(
            ["bash", str(script), command], cwd=checkout, capture_output=True, text=True,
            env={**os.environ, "DATA_URL": str(data_repo), "PITCHWX_DATA_DIR": str(folder)})
        assert done.returncode == 0, done.stderr
