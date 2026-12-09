"""Download hourly METAR observations from the Iowa Environmental Mesonet.

The IEM archive redistributes U.S. National Weather Service observations,
which are public-domain government data. Station IDs drop the leading "K"
for U.S. airports (KOAK -> "OAK").
"""

from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ["tmpf", "dwpf", "alti", "drct", "sknt", "gust"]


def fetch_metars(station: str, start: date, end: date, timeout: int = 120) -> pd.DataFrame:
    """Routine and special METARs for one station, start..end inclusive, in UTC.

    The IEM service stops before its end date, so the request runs one day past
    `end` and the result is trimmed back to `end` (UTC).
    """
    stop = end + timedelta(days=1)
    params = [
        ("station", station.upper().removeprefix("K") if len(station) == 4 else station.upper()),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"),
        ("missing", "M"),
        ("trace", "T"),
        ("direct", "no"),
        ("report_type", "3"),
        ("report_type", "4"),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", stop.year), ("month2", stop.month), ("day2", stop.day),
    ]
    params += [("data", f) for f in FIELDS]
    resp = requests.get(IEM_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), na_values=["M", "T"])
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    for col in FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["valid"] < pd.Timestamp(stop, tz="UTC")]
    return df.sort_values("valid").reset_index(drop=True)


def cache_season(station: str, season: int, out_dir: Path) -> Path:
    """Fetch March-November for a season and cache it as Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{station.upper()}_{season}.parquet"
    if not path.exists():
        df = fetch_metars(station, date(season, 3, 1), date(season, 11, 30))
        df.to_parquet(path, index=False)
    return path
