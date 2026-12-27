"""Per-game details from the MLB Stats API live feed.

The feed fills three gaps that Statcast leaves:
- a timestamp for every pitch (playEvents[*].startTime)
- the field's orientation and elevation (venue.location.azimuthAngle / elevation)
- whether a retractable roof was open or closed (weather.condition)

Usage is subject to MLB's terms (see gdx.mlb.com/components/copyright.txt);
cache locally, don't redistribute.
"""

from __future__ import annotations

import pandas as pd
import requests

FEED_URL = "https://statsapi.mlb.com/api/v1.1/game/{pk}/feed/live"
CLOSED_CONDITIONS = {"roof closed", "dome"}


def fetch_feed(game_pk: int, timeout: int = 60, fields: str | None = None) -> dict:
    """Fetch a game's live feed.

    `fields` is an optional comma-separated list of feed fields. The full feed
    is about 35x larger than a trimmed one for the same values.
    """
    params = {"fields": fields} if fields else None
    resp = requests.get(FEED_URL.format(pk=game_pk), params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def game_context(feed: dict) -> dict:
    """Venue geometry, roof state and the official game-time weather line.

    roof_closed is None when the feed has no weather condition, so callers do not
    mistake a missing roof state for an open roof.
    """
    gd = feed.get("gameData", {})
    venue = gd.get("venue", {})
    loc = venue.get("location", {})
    field = venue.get("fieldInfo", {})
    wx = gd.get("weather", {})
    condition = (wx.get("condition") or "").strip()
    return {
        "game_pk": gd.get("game", {}).get("pk"),
        "venue_id": venue.get("id"),
        "venue_name": venue.get("name"),
        "cf_bearing_deg": loc.get("azimuthAngle"),
        "venue_elevation_ft": loc.get("elevation"),
        "roof_type": field.get("roofType"),
        "weather_condition": condition,
        "weather_temp_f": pd.to_numeric(wx.get("temp"), errors="coerce"),
        "weather_wind": wx.get("wind"),
        "roof_closed": condition.lower() in CLOSED_CONDITIONS if condition else None,
    }


def parse_roof_closed(values: pd.Series) -> pd.Series:
    """Normalize roof_closed CSV/feed values to nullable booleans.

    Missing, empty, and unrecognized values become <NA> instead of False, so an
    unknown roof state is never treated as an open roof.
    """
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_bool_dtype(s.dtype):
        return s.astype("boolean")
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    if pd.api.types.is_numeric_dtype(s.dtype):
        out[s.eq(1).fillna(False)] = True
        out[s.eq(0).fillna(False)] = False
        return out
    text = s.astype("string").str.strip().str.lower()
    out[text.isin({"true", "1", "yes", "y", "t"}).fillna(False)] = True
    out[text.isin({"false", "0", "no", "n", "f"}).fillna(False)] = False
    return out


def roof_closed_flag(values: pd.Series) -> pd.Series:
    """Boolean roof-closed flag for analysis; missing/unknown falls back to outdoor."""
    return parse_roof_closed(values).fillna(False).astype(bool)


def pitch_times(feed: dict) -> pd.DataFrame:
    """One row per pitch, keyed to Statcast's (at_bat_number, pitch_number)."""
    pk = feed.get("gameData", {}).get("game", {}).get("pk")
    rows = []
    for play in feed.get("liveData", {}).get("plays", {}).get("allPlays", []):
        ab = play.get("about", {}).get("atBatIndex")
        if ab is None:
            continue
        for ev in play.get("playEvents", []):
            if ev.get("isPitch") and ev.get("startTime"):
                rows.append({
                    "game_pk": pk,
                    "at_bat_number": ab + 1,  # Statcast counts from 1
                    "pitch_number": ev.get("pitchNumber"),
                    "pitch_time_utc": pd.Timestamp(ev["startTime"]),
                })
    return pd.DataFrame(rows, columns=["game_pk", "at_bat_number", "pitch_number",
                                       "pitch_time_utc"])
