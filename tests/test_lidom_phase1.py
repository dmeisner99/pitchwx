"""Offline tests for LIDOM Phase 1 (backfill and movement test)."""

from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lidom_backfill as backfill  # noqa: E402
import lidom_movement as movement  # noqa: E402

from pitchwx.lidom import statsapi  # noqa: E402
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
    assert list(schedule["game_pk"]) == [1, 2, 3, 4]
    # Missing officialDate falls back to the schedule day's date.
    assert schedule.loc[schedule.game_pk == 2, "official_date"].iloc[0] == "2026-12-20"

    final = backfill.filter_final_games(schedule)
    assert list(final["game_pk"]) == [1, 2]
    assert set(final["game_type"]) == {"R", "L"}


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
    assert calls == [("MDJB", date(2026, 10, 4), date(2026, 10, 5))]
    assert out["valid"].dt.date.nunique() == 5
    assert (cache_dir / "MDJB_2026.parquet").exists()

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

    pitches_df, games_df = backfill.run_backfill(
        2026, start=date(2026, 12, 20), end=date(2026, 12, 20), out=tmp_path,
        fetcher=lambda pk: feed, metar_fetcher=fake_metars,
    )
    assert len(pitches_df) == 4
    assert set(pitches_df["season"]) == {2026}
    assert list(games_df["game_pk"]) == [999001]
    row = games_df.iloc[0]
    assert row["air_source"] == "primary"
    assert row["station"] == "MDJB"
    assert row["elevation_source"] == "station"
    assert row["elevation_ft"] == pytest.approx(100.0)
    assert "dair_pct" in games_df.columns
    assert bool(row["thin_norm"])
    assert (tmp_path / "raw" / "999001.json.gz").exists()
    assert (tmp_path / "lidom_pitches_2026.parquet").exists()
    assert (tmp_path / "lidom_games_2026.parquet").exists()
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
        out_dir / "lidom_games_2026.parquet", index=False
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
