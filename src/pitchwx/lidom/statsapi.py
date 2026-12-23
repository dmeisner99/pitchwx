"""MLB Stats API helpers for LIDOM games.

Responses are governed by MLB's terms (individual, non-commercial, non-bulk
use; see http://gdx.mlb.com/components/copyright.txt). Do not commit or
redistribute Stats API data.

All requests are throttled to at most two per second, retried with backoff,
and identify pitchwx with a descriptive User-Agent.
"""

from __future__ import annotations

import copy
import logging
import time
from datetime import date
from typing import Any

import pandas as pd
import requests

from .config import LIDOM_GAME_TYPES, LIDOM_LEAGUE_ID, LIDOM_SPORT_ID

logger = logging.getLogger(__name__)

BASE_URL = "https://statsapi.mlb.com"
SCHEDULE_URL = f"{BASE_URL}/api/v1/schedule"
FEED_URL = f"{BASE_URL}/api/v1.1/game/{{pk}}/feed/live"
TIMESTAMPS_URL = f"{BASE_URL}/api/v1.1/game/{{pk}}/feed/live/timestamps"
DIFF_URL = f"{BASE_URL}/api/v1.1/game/{{pk}}/feed/live/diffPatch"
USER_AGENT = "pitchwx/0.1 (+https://github.com/dmeisner99/pitchwx; LIDOM research)"

MIN_REQUEST_INTERVAL_S = 0.5
MAX_ATTEMPTS = 3
BACKOFF_S = 2.0
DEFAULT_POLL_WAIT_S = 10.0

_LAST_REQUEST_AT = 0.0
_DIFF_SHAPES_LOGGED: set[int] = set()


def _throttle() -> None:
    """Space requests at least MIN_REQUEST_INTERVAL_S apart (<= 2 per second)."""
    global _LAST_REQUEST_AT
    now = time.monotonic()
    wait = MIN_REQUEST_INTERVAL_S - (now - _LAST_REQUEST_AT)
    if wait > 0:
        time.sleep(wait)
    _LAST_REQUEST_AT = time.monotonic()


def _get_json(url: str, params: dict | None = None, timeout: int = 60) -> Any:
    """GET JSON with retries, exponential backoff and a descriptive User-Agent."""
    headers = {"User-Agent": USER_AGENT}
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        _throttle()
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(BACKOFF_S * (2**attempt))
    raise RuntimeError(f"Stats API request failed after {MAX_ATTEMPTS} attempts: {url}") from (
        last_error
    )


def parse_schedule(payload: dict) -> pd.DataFrame:
    """Flatten a Stats API schedule response into one row per game."""
    rows = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            teams = game.get("teams", {})
            home = teams.get("home", {})
            away = teams.get("away", {})
            venue = game.get("venue", {})
            status = game.get("status", {})
            weather = game.get("weather", {}) or {}
            rows.append({
                "game_pk": game.get("gamePk"),
                "official_date": game.get("officialDate") or day.get("date"),
                "start_utc": pd.Timestamp(game["gameDate"]) if game.get("gameDate") else pd.NaT,
                "venue_id": venue.get("id"),
                "venue_name": venue.get("name"),
                "status": status.get("detailedState"),
                "game_type": game.get("gameType"),
                "home_team": home.get("team", {}).get("name"),
                "away_team": away.get("team", {}).get("name"),
                "home_team_id": home.get("team", {}).get("id"),
                "away_team_id": away.get("team", {}).get("id"),
                "home_probable_pitcher_id": home.get("probablePitcher", {}).get("id"),
                "home_probable_pitcher": home.get("probablePitcher", {}).get("fullName"),
                "away_probable_pitcher_id": away.get("probablePitcher", {}).get("id"),
                "away_probable_pitcher": away.get("probablePitcher", {}).get("fullName"),
                "weather_condition": weather.get("condition"),
                "weather_temp_f": pd.to_numeric(weather.get("temp"), errors="coerce"),
                "weather_wind": weather.get("wind"),
            })
    return pd.DataFrame(rows)


def schedule(day: date) -> pd.DataFrame:
    """LIDOM schedule for one local official date (regular season and round robin).

    The Stats API `date` filter is the game's local (Dominican) official date,
    not a UTC date.
    """
    payload = _get_json(
        SCHEDULE_URL,
        {
            "sportId": LIDOM_SPORT_ID,
            "leagueId": LIDOM_LEAGUE_ID,
            "date": day.isoformat(),
            "gameType": LIDOM_GAME_TYPES,
            "hydrate": "venue,weather,probablePitcher",
        },
    )
    return parse_schedule(payload)


def schedule_range(start: date, end: date) -> pd.DataFrame:
    """LIDOM schedule between two local official dates, inclusive."""
    payload = _get_json(
        SCHEDULE_URL,
        {
            "sportId": LIDOM_SPORT_ID,
            "leagueId": LIDOM_LEAGUE_ID,
            "startDate": start.isoformat(),
            "endDate": end.isoformat(),
            "gameType": LIDOM_GAME_TYPES,
            "hydrate": "venue,weather,probablePitcher",
        },
    )
    return parse_schedule(payload)


def feed(game_pk: int, fields: str | None = None) -> dict:
    """Full live feed for one game, optionally trimmed with a `fields` list."""
    params = {"fields": fields} if fields else None
    return _get_json(FEED_URL.format(pk=game_pk), params=params)


def timestamps(game_pk: int) -> list[str]:
    """Available feed timecodes for incremental polling."""
    payload = _get_json(TIMESTAMPS_URL.format(pk=game_pk))
    if isinstance(payload, list):
        return [str(t) for t in payload]
    return []


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _pointer_tokens(path: str) -> list[str]:
    if path in ("", "/"):
        return []
    if not path.startswith("/"):
        raise ValueError(f"Invalid JSON patch path: {path!r}")
    return [_unescape(part) for part in path[1:].split("/")]


def _resolve_parent(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens[:-1]:
        node = node[int(token)] if isinstance(node, list) else node[token]
    return node


def _get_value(doc: Any, tokens: list[str]) -> Any:
    parent = _resolve_parent(doc, tokens)
    if isinstance(parent, list):
        return parent[int(tokens[-1])]
    return parent[tokens[-1]]


def apply_json_patch(document: dict, ops: list[dict]) -> dict:
    """Apply RFC 6902-style JSON patch operations to a copy of `document`."""
    doc = copy.deepcopy(document)
    for op in ops:
        if not isinstance(op, dict) or "op" not in op or "path" not in op:
            raise ValueError(f"Malformed JSON patch op: {op!r}")
        kind = op["op"]
        tokens = _pointer_tokens(op["path"])
        if kind == "test":
            current = _get_value(doc, tokens) if tokens else doc
            if current != op.get("value"):
                raise ValueError(f"JSON patch test failed at {op['path']}")
            continue
        if not tokens:
            if kind in {"add", "replace"}:
                doc = copy.deepcopy(op.get("value"))
                continue
            raise ValueError(f"Unsupported JSON patch op {kind!r} at root")
        parent = _resolve_parent(doc, tokens)
        key = tokens[-1]
        if kind in {"add", "replace"}:
            value = copy.deepcopy(op.get("value"))
            if isinstance(parent, list):
                if key == "-":
                    parent.append(value)
                elif kind == "add":
                    parent.insert(int(key), value)
                else:
                    parent[int(key)] = value
            else:
                parent[key] = value
        elif kind == "remove":
            if isinstance(parent, list):
                del parent[int(key)]
            else:
                del parent[key]
        elif kind in {"move", "copy"}:
            if kind == "move":
                src = _pointer_tokens(op["from"])
                source_parent = _resolve_parent(doc, src)
                if isinstance(source_parent, list):
                    value = source_parent.pop(int(src[-1]))
                else:
                    value = source_parent.pop(src[-1])
            else:
                value = copy.deepcopy(_get_value(doc, _pointer_tokens(op["from"])))
            if isinstance(parent, list):
                if key == "-":
                    parent.append(value)
                else:
                    parent.insert(int(key), value)
            else:
                parent[key] = value
        else:
            raise ValueError(f"Unsupported JSON patch op: {kind!r}")
    return doc


def poll_wait_seconds(game_feed: dict, default: float = DEFAULT_POLL_WAIT_S) -> float:
    """Server-requested poll interval (never faster than 10 seconds)."""
    raw = (game_feed.get("metaData") or {}).get("wait", default)
    try:
        wait = float(raw)
    except (TypeError, ValueError):
        wait = default
    if not (wait > 0):
        wait = default
    return max(DEFAULT_POLL_WAIT_S, wait)


def _log_diff_shape_once(game_pk: int, shape: str) -> None:
    if game_pk not in _DIFF_SHAPES_LOGGED:
        _DIFF_SHAPES_LOGGED.add(game_pk)
        logger.info("statsapi: diff response shape for game %s: %s", game_pk, shape)


def _diff_ops(payload: list) -> tuple[str, list[dict]]:
    """Return (shape, patch ops) for the diff endpoint's list responses."""
    if not payload:
        return "empty", []
    if all(isinstance(item, dict) and "diff" in item for item in payload):
        ops: list[dict] = []
        for group in payload:
            group_ops = group.get("diff")
            if not isinstance(group_ops, list):
                raise ValueError("diff group is not a list of ops")
            ops.extend(group_ops)
        return "grouped", ops
    return "flat", payload


def diff(game_pk: int, since: str, base_feed: dict | None = None) -> dict:
    """Incremental feed update since a timecode, falling back to a full feed.

    The diff endpoint returns a full feed object (when the client is far
    behind), a flat JSON-patch list, or a list of {"diff": [ops]} groups. The
    list format is unverified against live games, so the response shape is
    logged once per game. If patching fails or no base feed was supplied, the
    full feed is fetched instead.
    """
    payload = _get_json(DIFF_URL.format(pk=game_pk), {"startTimecode": since})
    if isinstance(payload, dict):
        _log_diff_shape_once(game_pk, "full_feed")
        return payload
    if isinstance(payload, list):
        try:
            shape, ops = _diff_ops(payload)
        except ValueError:
            _log_diff_shape_once(game_pk, "invalid")
            return feed(game_pk)
        _log_diff_shape_once(game_pk, shape)
        if base_feed is not None:
            try:
                return apply_json_patch(base_feed, ops)
            except (KeyError, IndexError, TypeError, ValueError):
                return feed(game_pk)
        return feed(game_pk)
    _log_diff_shape_once(game_pk, type(payload).__name__)
    return feed(game_pk)
