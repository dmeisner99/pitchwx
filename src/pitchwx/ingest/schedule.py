"""Game start times and venues from the MLB Stats API.

Statcast rows carry a game date but not a clock time, so first-pitch times
come from the schedule endpoint, keyed by game_pk.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


def fetch_schedule(
    start: date,
    end: date,
    timeout: int = 60,
    sport_id: int = 1,
    league_id: int | None = None,
    game_types: str = "R,F,D,L,W",
    hydrate: str | None = None,
) -> pd.DataFrame:
    """Scheduled games between two dates (inclusive).

    Defaults to MLB (sportId=1). Pass sport_id/league_id for other leagues,
    for example LIDOM (sport_id=17, league_id=131).
    """
    params = {
        "sportId": sport_id,
        "startDate": start.isoformat(),
        "endDate": end.isoformat(),
        "gameType": game_types,
    }
    if league_id is not None:
        params["leagueId"] = league_id
    if hydrate:
        params["hydrate"] = hydrate
    resp = requests.get(SCHEDULE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    rows = []
    for day in resp.json().get("dates", []):
        for g in day.get("games", []):
            rows.append({
                "game_pk": g["gamePk"],
                "start_utc": pd.Timestamp(g["gameDate"]),
                "venue_id": g.get("venue", {}).get("id"),
                "venue_name": g.get("venue", {}).get("name"),
                "status": g.get("status", {}).get("detailedState"),
            })
    return pd.DataFrame(rows)
