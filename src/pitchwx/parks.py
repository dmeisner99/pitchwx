"""Ballpark metadata: nearest weather station, elevation, orientation, roof."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import pandas as pd


@lru_cache(maxsize=1)
def load_parks() -> pd.DataFrame:
    with files("pitchwx.data").joinpath("parks.csv").open() as f:
        return pd.read_csv(f)


@lru_cache(maxsize=1)
def load_dev_parks() -> pd.DataFrame:
    """The development set: one open-air park per climate regime."""
    with files("pitchwx.data").joinpath("dev_parks.csv").open() as f:
        return pd.read_csv(f)


# Statcast relabels the Athletics as "ATH" in every season, including their
# Oakland years.
ALIASES = {("ATH", season): "OAK" for season in range(2015, 2025)}


def park_for(home_team: str, season: int) -> pd.Series:
    home_team = ALIASES.get((home_team, season), home_team)
    parks = load_parks()
    hit = parks[(parks["home_team"] == home_team)
                & (parks["first_season"] <= season) & (parks["last_season"] >= season)]
    if len(hit) != 1:
        raise KeyError(f"No unique park for {home_team} in {season} (found {len(hit)})")
    return hit.iloc[0]
