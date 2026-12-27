"""Tests for the free-agent analysis helpers in scripts/fa_2026_analysis.py."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fa_2026_analysis as fa  # noqa: E402


def test_game_air_unknown_roof_falls_back_to_outdoor_metar():
    games = pd.DataFrame({
        "game_pk": [1, 2],
        "venue_name": ["Test Park", "Test Park"],
        "venue_elevation_ft": [100.0, 100.0],
        "mlb_temp_f": ["70", "70"],
        "first_pitch_utc": ["2026-06-01T23:00:00Z", "2026-06-02T23:00:00Z"],
        "roof_closed": [None, "True"],
    })
    obs = pd.DataFrame({
        "station": ["TST", "TST"],
        "valid": pd.to_datetime(["2026-06-01T23:00:00Z", "2026-06-02T23:00:00Z"], utc=True),
        "dwpf": [40.0, 40.0],
        "alti": [29.92, 29.92],
    })
    stations = pd.DataFrame(
        {"station": ["TST"], "backup_station": [None]}, index=["Test Park"]
    )
    out = fa.game_air(games, (obs, stations)).set_index("game_pk")
    # Unknown roof state uses the outdoor METAR dew point; a closed roof uses indoor RH.
    assert out.loc[1, "air_source"] == "metar:station"
    assert out.loc[1, "dew_f"] == pytest.approx(40.0)
    assert out.loc[2, "dew_f"] != pytest.approx(40.0)
