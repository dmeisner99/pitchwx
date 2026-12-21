"""Tests for weather.match and scripts/match_pitches_to_metars.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from pitchwx.weather.match import match_pitches_to_metars

ROOT = Path(__file__).resolve().parents[1]


def _pitches():
    return pd.DataFrame({
        "game_pk": [1, 1, 1],
        "at_bat_number": [1, 1, 2],
        "pitch_number": [1, 2, 1],
        "inning": [1, 9, 9],
        "inning_topbot": ["Top", "Top", "Bot"],
        "pitch_type": ["FF", "SL", "CH"],
    })


def _games(**overrides):
    row = {
        "game_pk": 1, "start_utc": pd.Timestamp("2025-06-01T18:00Z"),
        "station": "LGA", "backup_station": "JFK", "elevation_ft": 55.0,
        "cf_bearing_deg": 0.0, "roof": "open", "roof_closed": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _metars():
    return pd.DataFrame({
        "station": ["LGA", "LGA"],
        "valid": pd.to_datetime(["2025-06-01T17:53Z", "2025-06-01T20:00Z"], utc=True),
        "tmpf": [60.0, 70.0], "dwpf": [50.0, 55.0], "alti": [29.92, 29.90],
        "drct": [180.0, 200.0], "sknt": [10.0, 5.0],
    })


def test_matches_each_pitch_to_latest_preceding_metar():
    out = match_pitches_to_metars(_pitches(), _games(), _metars())
    assert len(out) == 3
    assert out["pitch_type"].tolist() == ["FF", "SL", "CH"]
    assert out["obs_time_utc"].dt.strftime("%H:%M").tolist() == ["17:53", "20:00", "20:00"]
    assert out["metar_station"].tolist() == ["LGA", "LGA", "LGA"]
    assert out["source"].tolist() == ["metar:LGA"] * 3
    assert out["metar_tmpf"].tolist() == [60.0, 70.0, 70.0]
    assert out["air_density"].between(1.1, 1.3).all()
    assert out["wind_out_mph"].abs().gt(0).all()
    assert out["metar_age_min"].iloc[2] == pytest.approx(41.5)


def test_primary_gap_falls_back_to_backup_station():
    metars = pd.DataFrame({
        "station": ["LGA", "JFK"],
        "valid": pd.to_datetime(["2025-06-01T12:00Z", "2025-06-01T17:30Z"], utc=True),
        "tmpf": [50.0, 62.0], "dwpf": [40.0, 52.0], "alti": [29.9, 29.9],
        "drct": [180.0, 200.0], "sknt": [10.0, 8.0],
    })
    out = match_pitches_to_metars(_pitches().iloc[:1], _games(), metars)
    assert out.loc[0, "metar_station"] == "JFK"
    assert out.loc[0, "source"] == "metar:JFK"
    assert out.loc[0, "metar_tmpf"] == 62.0


def test_unmatched_pitch_is_kept_with_blank_weather():
    metars = _metars().assign(valid=pd.to_datetime(["2025-06-01T12:00Z", "2025-06-01T13:00Z"],
                                                   utc=True))
    metars["station"] = "JFK"
    out = match_pitches_to_metars(_pitches().iloc[:1], _games(), metars)
    assert len(out) == 1
    assert pd.isna(out.loc[0, "obs_time_utc"])
    assert pd.isna(out.loc[0, "air_density"])
    assert pd.isna(out.loc[0, "wind_out_mph"])


def test_exact_times_override_inning_estimate():
    exact = pd.DataFrame({
        "game_pk": [1], "at_bat_number": [1], "pitch_number": [1],
        "pitch_time_utc": [pd.Timestamp("2025-06-01T20:10Z")],
    })
    out = match_pitches_to_metars(_pitches().iloc[:1], _games(), _metars(), exact_times=exact)
    assert out.loc[0, "pitch_time_utc"] == pd.Timestamp("2025-06-01T20:10Z")
    assert out.loc[0, "obs_time_utc"] == pd.Timestamp("2025-06-01T20:00Z")
    assert out.loc[0, "metar_tmpf"] == 70.0


def test_roof_handling_for_matched_pitches():
    pitches = pd.DataFrame({
        "game_pk": [1, 2, 3, 4],
        "at_bat_number": [1] * 4, "pitch_number": [1] * 4,
        "inning": [1] * 4, "inning_topbot": ["Top"] * 4,
    })
    games = pd.DataFrame({
        "game_pk": [1, 2, 3, 4],
        "start_utc": pd.Timestamp("2025-06-01T18:00Z"),
        "station": "LGA", "backup_station": None, "elevation_ft": 55.0,
        "cf_bearing_deg": 0.0,
        "roof": ["open", "umbrella", "retractable", "retractable"],
        "roof_closed": pd.Series([False, True, True, None], dtype="object"),
    })
    out = match_pitches_to_metars(pitches, games, _metars().iloc[:1])
    assert out["metar_tmpf"].notna().all()   # raw METAR match kept for every roof
    assert out.loc[0, "air_density"] == pytest.approx(out.loc[1, "air_density"])
    assert out.loc[1, "wind_out_mph"] == 0
    assert pd.isna(out.loc[2, "air_density"]) and pd.isna(out.loc[2, "wind_out_mph"])
    assert pd.isna(out.loc[3, "air_density"]) and pd.isna(out.loc[3, "wind_out_mph"])


def test_cli_discovers_and_writes_matches(tmp_path):
    data = tmp_path / "pitchwx-data"
    (data / "pitchwx_pitches_2026").mkdir(parents=True)
    (data / "pitchwx_metars").mkdir(parents=True)
    pitches = pd.DataFrame({
        "game_pk": [1, 1], "game_date": ["2026-05-01", "2026-05-01"],
        "home_team": ["NYY", "NYY"], "away_team": ["BOS", "BOS"],
        "inning": [1, 9], "inning_topbot": ["Top", "Top"],
        "at_bat_number": [1, 1], "pitch_number": [1, 2],
        "pitch_type": ["FF", "SL"],
    })
    pitches.to_parquet(data / "pitchwx_pitches_2026" / "statcast_2026_pitches.parquet",
                       index=False)
    pd.DataFrame([{
        "game_pk": 1, "game_date": "2026-05-01", "venue_name": "Yankee Stadium",
        "venue_elevation_ft": 55.0, "cf_bearing_deg": 0.0, "roof_type": "Open",
        "roof_closed": False, "first_pitch_utc": "2026-05-01T18:00:00Z",
    }]).to_csv(data / "pitchwx_pitches_2026" / "game_details_2026.csv", index=False)
    pd.DataFrame({
        "station": ["LGA", "LGA"],
        "valid": ["2026-05-01 17:53", "2026-05-01 20:00"],
        "tmpf": [60.0, 70.0], "dwpf": [50.0, 55.0], "alti": [29.92, 29.90],
        "drct": [180, 200], "sknt": [10, 5],
    }).to_csv(data / "pitchwx_metars" / "metars_2026.csv", index=False)
    pd.DataFrame([{"venue_name": "Yankee Stadium", "station": "LGA",
                   "backup_station": "JFK"}]).to_csv(
        data / "pitchwx_metars" / "venue_stations_2026.csv", index=False)

    out_dir = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "match_pitches_to_metars.py"),
         "--data", str(data), "--out", str(out_dir)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    out = pd.read_parquet(out_dir / "pitches_with_metars.parquet")
    assert len(out) == 2
    assert out["metar_station"].tolist() == ["LGA", "LGA"]
    assert out["metar_tmpf"].tolist() == [60.0, 70.0]
    assert out["obs_time_utc"].notna().all()
