import numpy as np
import pandas as pd
import pytest

from pitchwx.weather.density import (
    air_density,
    density_from_metar,
    density_ratio,
    station_pressure_hpa,
)
from pitchwx.weather.join import attach_weather
from pitchwx.weather.observations import (
    STANDARD_COLUMNS,
    dewpoint_from_rh,
    from_metar,
    from_onsite_csv,
    prefer_onsite,
)
from pitchwx.weather.wind import field_components


def test_standard_atmosphere_density():
    # ISA sea level: 15 C, 1013.25 hPa, dry air -> 1.225 kg/m^3
    assert air_density(15.0, -80.0, 1013.25) == pytest.approx(1.225, abs=0.001)


def test_altimeter_at_sea_level_adds_nws_offset():
    # NWS formula: at sea level, station pressure = altimeter setting + 0.3 hPa
    assert station_pressure_hpa(29.92, 0.0) == pytest.approx(29.92 * 33.8639 + 0.3, rel=1e-9)


def test_koak_during_german_perfect_game():
    # KOAK 290153Z: 14.4 C / 10.6 C, A2993, field ~25 ft
    rho = density_from_metar(57.9, 51.1, 29.93, 25)
    assert rho == pytest.approx(1.22, abs=0.005)


def test_coors_is_about_80_percent_of_sea_level():
    rho = density_from_metar(75, 45, 30.00, 5200)
    assert 0.78 < density_ratio(rho) < 0.84


def test_humid_air_is_less_dense():
    assert air_density(30, 25, 1013) < air_density(30, 0, 1013)


def test_wind_components():
    # Wind from the south (180) with center field due north (0): blowing straight out
    out, cross, pitch = field_components(180, 10, 0)
    assert out == pytest.approx(10)
    assert cross == pytest.approx(0, abs=1e-9)
    assert pitch == pytest.approx(-10)
    # Wind from the west (270), CF north: blowing toward the right-field side
    out, cross, _ = field_components(270, 10, 0)
    assert out == pytest.approx(0, abs=1e-9)
    assert cross == pytest.approx(10)
    # Calm
    out, cross, _ = field_components(np.nan, 0, 0)
    assert out == 0 and cross == 0


def test_dewpoint_from_rh():
    assert dewpoint_from_rh(20, 100) == pytest.approx(20, abs=0.01)
    assert dewpoint_from_rh(20, 50) == pytest.approx(9.3, abs=0.2)


def test_onsite_csv(tmp_path):
    p = tmp_path / "kestrel.csv"
    p.write_text("time_utc,temp_f,rh,station_pressure_inhg,wind_from_deg,wind_mph\n"
                 "2023-06-29T02:00:00Z,57.9,78,29.90,280,15\n")
    obs = from_onsite_csv(p)
    assert obs.loc[0, "source"] == "onsite:kestrel"
    assert obs.loc[0, "station_pressure_hpa"] == pytest.approx(29.90 * 33.8639)


def test_prefer_onsite_fills_only_outside_the_onsite_span():
    def frame(times, source):
        rows = []
        for t in times:
            rows.append({"obs_time_utc": pd.Timestamp(t), "temp_c": 20.0, "dewpoint_c": 10.0,
                         "station_pressure_hpa": 1013.0, "wind_from_deg": 180.0,
                         "wind_speed_mph": 5.0, "source": source})
        return pd.DataFrame(rows)[STANDARD_COLUMNS]

    onsite = frame(["2025-06-01T01:00Z", "2025-06-01T03:00Z"], "onsite:kestrel")
    metar = frame(["2025-06-01T00:00Z", "2025-06-01T01:30Z",
                   "2025-06-01T02:00Z", "2025-06-01T04:00Z"], "metar:TEST")
    out = prefer_onsite(onsite, metar)
    # 01:30Z and 02:00Z fall inside the on-site span, so they are not used (gaps stay gaps).
    assert out["obs_time_utc"].dt.strftime("%H:%M").tolist() == ["00:00", "01:00", "03:00", "04:00"]
    assert out["source"].tolist() == ["metar:TEST", "onsite:kestrel",
                                      "onsite:kestrel", "metar:TEST"]
    assert prefer_onsite(None, metar) is metar


def _toy(roof: str):
    pitches = pd.DataFrame({"game_pk": [1, 1], "inning": [1, 9],
                            "inning_topbot": ["Top", "Bot"], "pfx_z": [-1.0, -1.1]})
    schedule = pd.DataFrame({"game_pk": [1],
                             "start_utc": [pd.Timestamp("2023-06-29T01:40Z")]})
    metars = pd.DataFrame({
        "valid": pd.to_datetime(["2023-06-29T00:53Z", "2023-06-29T01:53Z",
                                 "2023-06-29T02:53Z", "2023-06-29T03:53Z"], utc=True),
        "tmpf": [60.8, 57.9, 57.0, 55.9], "dwpf": [51.8, 51.1, 51.1, 51.1],
        "alti": [29.93, 29.93, 29.94, 29.94], "drct": [280, 290, 270, 280],
        "sknt": [13, 14, 13, 10],
    })
    park = pd.Series({"elevation_ft": 25, "cf_bearing_deg": 60.0, "roof": roof})
    return attach_weather(pitches, schedule, from_metar(metars, 25, "OAK"), park)


def test_join_assigns_latest_observation():
    out = _toy("open")
    # First-inning pitch (01:40Z) gets the 00:53Z report; 9th inning gets 03:53Z.
    assert list(out["obs_time_utc"].dt.strftime("%H:%M")) == ["00:53", "03:53"]
    assert out["air_density"].between(1.20, 1.24).all()


def test_closed_roof_without_onsite_data_is_blank():
    assert _toy("dome")["air_density"].isna().all()


def test_fetch_metars_includes_end_day(monkeypatch):
    from datetime import date

    from pitchwx.ingest import metar

    seen = {}

    class Resp:
        text = ("station,valid,tmpf,dwpf,alti,drct,sknt,gust\n"
                "OAK,2023-06-28 23:53,60,50,29.92,270,10,M\n"
                "OAK,2023-06-29 00:53,59,50,29.92,270,8,M\n")

        def raise_for_status(self):
            pass

    def fake_get(url, params, timeout):
        seen.update(params)
        return Resp()

    monkeypatch.setattr(metar.requests, "get", fake_get)
    df = metar.fetch_metars("KOAK", date(2023, 6, 28), date(2023, 6, 28))
    assert seen["day2"] == 29          # IEM's end date is exclusive, so ask for the next day
    assert len(df) == 1                # and trim back to the requested day
