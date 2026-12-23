"""Turn a Stats API live feed into one tidy row per pitch.

Movement uses pitchData.breaks:
- breakVerticalInduced is in inches and matches Statcast pfx_z * 12.
- breakHorizontal is in inches with the opposite sign of Statcast pfx_x * 12,
  so break_h_in is stored as -breakHorizontal.
movement_in is the magnitude of those two components.

ABS challenges appear as reviewDetails (reviewType "MJ"). Pitch-level reviews
sit on the pitch event; a challenge on a plate appearance's final pitch is
stored on the play and is attached here to that play's last pitch.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

PITCH_COLUMNS = [
    "game_pk", "game_date_utc", "venue_id", "inning", "half", "at_bat_index",
    "pitch_number", "start_time_utc", "pitcher_id", "pitcher_name", "batter_id",
    "stand", "p_throws", "balls", "strikes", "pitch_type", "call_code",
    "start_speed", "extension", "spin_rate", "spin_direction", "break_h_in",
    "ivb_in", "movement_in", "x0", "y0", "z0", "vx0", "vy0", "vz0", "ax", "ay",
    "az", "px", "pz", "sz_top", "sz_bot", "launch_speed", "launch_angle",
    "total_distance", "abs_challenged", "abs_overturned", "abs_challenger_side",
]

ABS_REVIEW_TYPE = "MJ"


def _num(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _collect_reviews(source: Any, found: list[dict]) -> None:
    for review in _as_list(source):
        if not isinstance(review, dict):
            continue
        if review.get("reviewType") == ABS_REVIEW_TYPE:
            found.append(review)
        if review.get("additionalReviews"):
            _collect_reviews(review["additionalReviews"], found)


def abs_reviews(*sources: Any) -> list[dict]:
    """Collect ABS (reviewType "MJ") reviews, including additionalReviews."""
    found: list[dict] = []
    for source in sources:
        _collect_reviews(source, found)
    return found


def _challenger_side(review: dict, batting_team_id: Any, fielding_team_id: Any) -> str | None:
    team = review.get("challengeTeamId")
    if team is None:
        return None
    if batting_team_id is not None and team == batting_team_id:
        return "batting"
    if fielding_team_id is not None and team == fielding_team_id:
        return "fielding"
    return None


def parse_feed(game_feed: dict) -> pd.DataFrame:
    """Convert a live feed dict to the tidy LIDOM pitch schema."""
    game_data = game_feed.get("gameData", {}) or {}
    game = game_data.get("game", {}) or {}
    venue = game_data.get("venue", {}) or {}
    teams = game_data.get("teams", {}) or {}
    home_id = (teams.get("home", {}) or {}).get("id")
    away_id = (teams.get("away", {}) or {}).get("id")

    game_pk = game.get("pk")
    game_datetime = (game_data.get("datetime", {}) or {}).get("dateTime")
    if not game_datetime:
        game_datetime = game.get("gameDate")
    game_date = pd.Timestamp(game_datetime) if game_datetime else pd.NaT
    venue_id = venue.get("id")

    plays = ((game_feed.get("liveData", {}) or {}).get("plays", {}) or {}).get(
        "allPlays", []
    ) or []
    rows = []
    for play in plays:
        about = play.get("about", {}) or {}
        matchup = play.get("matchup", {}) or {}
        half = (about.get("halfInning") or "").lower() or None
        if half == "top":
            batting_team_id, fielding_team_id = away_id, home_id
        elif half == "bottom":
            batting_team_id, fielding_team_id = home_id, away_id
        else:
            batting_team_id, fielding_team_id = None, None
        play_reviews = abs_reviews(play.get("reviewDetails"))

        events = play.get("playEvents", []) or []
        pitch_indexes = [i for i, ev in enumerate(events) if ev.get("isPitch")]
        last_pitch_index = pitch_indexes[-1] if pitch_indexes else None
        batter = matchup.get("batter", {}) or {}
        pitcher = matchup.get("pitcher", {}) or {}
        # Each playEvent's count is the count AFTER that event, so a pitch uses
        # the count from the previous event of any type (0-0 before the first).
        balls, strikes = 0, 0

        for index, ev in enumerate(events):
            if not ev.get("isPitch"):
                event_count = ev.get("count")
                if isinstance(event_count, dict):
                    balls = event_count.get("balls", balls)
                    strikes = event_count.get("strikes", strikes)
                continue
            details = ev.get("details", {}) or {}
            pitch_data = ev.get("pitchData", {}) or {}
            breaks = pitch_data.get("breaks", {}) or {}
            coords = pitch_data.get("coordinates", {}) or {}
            hit = ev.get("hitData", {}) or {}

            break_h_raw = _num(breaks.get("breakHorizontal"))
            ivb = _num(breaks.get("breakVerticalInduced"))
            break_h = -break_h_raw if math.isfinite(break_h_raw) else math.nan
            movement = (
                math.hypot(break_h_raw, ivb)
                if math.isfinite(break_h_raw) and math.isfinite(ivb)
                else math.nan
            )

            reviews = abs_reviews(ev.get("reviewDetails"))
            if last_pitch_index == index:
                reviews = reviews + play_reviews
            challenged = bool(reviews)
            overturned = any(bool(r.get("isOverturned")) for r in reviews)
            side = None
            if reviews:
                side = _challenger_side(reviews[-1], batting_team_id, fielding_team_id)

            pitch_type = (
                (details.get("type") or {}).get("code")
                if isinstance(details.get("type"), dict)
                else None
            )
            rows.append({
                "game_pk": game_pk,
                "game_date_utc": game_date,
                "venue_id": venue_id,
                "inning": about.get("inning"),
                "half": half,
                "at_bat_index": about.get("atBatIndex"),
                "pitch_number": ev.get("pitchNumber"),
                "start_time_utc": (
                    pd.Timestamp(ev["startTime"]) if ev.get("startTime") else pd.NaT
                ),
                "pitcher_id": pitcher.get("id"),
                "pitcher_name": pitcher.get("fullName"),
                "batter_id": batter.get("id"),
                "stand": (batter.get("batSide") or {}).get("code"),
                "p_throws": (pitcher.get("pitchHand") or {}).get("code"),
                "balls": balls,
                "strikes": strikes,
                "pitch_type": pitch_type,
                "call_code": details.get("code"),
                "start_speed": _num(pitch_data.get("startSpeed")),
                "extension": _num(pitch_data.get("extension")),
                "spin_rate": _num(breaks.get("spinRate")),
                "spin_direction": _num(breaks.get("spinDirection")),
                "break_h_in": break_h,
                "ivb_in": ivb,
                "movement_in": movement,
                "x0": _num(coords.get("x0")),
                "y0": _num(coords.get("y0")),
                "z0": _num(coords.get("z0")),
                "vx0": _num(coords.get("vX0")),
                "vy0": _num(coords.get("vY0")),
                "vz0": _num(coords.get("vZ0")),
                "ax": _num(coords.get("aX")),
                "ay": _num(coords.get("aY")),
                "az": _num(coords.get("aZ")),
                "px": _num(coords.get("pX")),
                "pz": _num(coords.get("pZ")),
                "sz_top": _num(pitch_data.get("strikeZoneTop")),
                "sz_bot": _num(pitch_data.get("strikeZoneBottom")),
                "launch_speed": _num(hit.get("launchSpeed")),
                "launch_angle": _num(hit.get("launchAngle")),
                "total_distance": _num(hit.get("totalDistance")),
                "abs_challenged": challenged,
                "abs_overturned": overturned,
                "abs_challenger_side": side,
            })
            event_count = ev.get("count")
            if isinstance(event_count, dict):
                balls = event_count.get("balls", balls)
                strikes = event_count.get("strikes", strikes)

    if not rows:
        return pd.DataFrame(columns=PITCH_COLUMNS)
    out = pd.DataFrame(rows)
    for col in ("start_time_utc", "game_date_utc"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out[PITCH_COLUMNS]
