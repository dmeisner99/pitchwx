"""Live fastball alerts: which mid-game changes to report, and the message text.

The three rules use a pitcher's main fastball (four-seam or sinker) and his last five:

    light    at least 2.0 mph slower than his season average
    fading   at least 1.5 mph slower than his first eight tonight
    flat     at least 3.0 inches less movement than his season average in this air

They come from 907,626 MLB plate appearances, 2022-2026 (scripts/live_rule_check.py).
With the same pitcher, pitch count, times through the order and batter quality, hitters
did better by the wOBA points in MLB_COST when a pitcher was in each state. Losing movement
during a game, and missing the zone, showed no clear cost, so they are not alerts.

LIDOM's live feed sometimes labels another pitch, usually a changeup, as a fastball: 3% of
its fastballs are 4+ mph under the pitcher's own median that night, against 0.1% in MLB.
``same_pitch`` leaves those out, because one or two in five can look like lost speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .expectation import expected_movement

FASTBALLS = ("FF", "SI")
WINDOW = 5            # fastballs averaged for "now"
FIRST = 8             # fastballs averaged for "how he started tonight"
LIGHT_MPH = 2.0
FADING_MPH = 1.5
FLAT_IN = 3.0
MISLABEL_MPH = 4.0    # this far under his own median tonight is probably another pitch

LIGHT, FADING, FLAT = "light", "fading", "flat"
# wOBA points (.001) and standard error, from scripts/live_rule_check.py.
MLB_COST = {LIGHT: (18, 5.5), FADING: (13, 3.7), FLAT: (19, 4.4)}

_NAMES = {"FF": ("four-seam", "recta de cuatro costuras"), "SI": ("sinker", "sinker")}


@dataclass(frozen=True)
class Alert:
    """One rule met by one pitcher, with the numbers behind it."""

    game_pk: int
    pitcher_id: int
    pitcher_name: str
    rule: str
    pitch_type: str
    half: str
    inning: int
    pitch_count: int
    time_utc: pd.Timestamp
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Each rule is reported once per pitcher and game."""
        return f"{self.game_pk}-{self.pitcher_id}-{self.rule}"


def same_pitch(speeds: pd.Series) -> pd.Series:
    """True for fastballs within MISLABEL_MPH of his median so far tonight, or faster."""
    return speeds > speeds.expanding().median() - MISLABEL_MPH


def main_fastball(
    fastballs: pd.DataFrame, baselines: pd.DataFrame, pitcher_id: int,
) -> tuple[str, pd.Series | None]:
    """The fastball he has thrown most this season, or among his first eight tonight."""
    if baselines is not None and not baselines.empty:
        known = baselines[(baselines["pitcher_id"] == pitcher_id)
                          & baselines["pitch_type"].isin(FASTBALLS)]
        if not known.empty:
            row = known.sort_values("pitches", ascending=False).iloc[0]
            return str(row["pitch_type"]), row
    return str(fastballs["pitch_type"].iloc[:FIRST].mode().iloc[0]), None


def find_alerts(
    pitches: pd.DataFrame,
    baselines: pd.DataFrame,
    dair_pct: float | None = None,
    coef: float = 1.0,
) -> list[Alert]:
    """Every alert in one game so far, in order; the first time each rule is met.

    ``dair_pct`` is tonight's air density against the density the baselines use.
    """
    found: list[Alert] = []
    if pitches is None or pitches.empty:
        return found
    pitches = pitches.sort_values(["at_bat_index", "pitch_number"], kind="stable")
    for pitcher_id, thrown in pitches.groupby("pitcher_id", sort=False):
        thrown = thrown.assign(pitch_count=range(1, len(thrown) + 1))
        fast = thrown[thrown["pitch_type"].isin(FASTBALLS) & thrown["start_speed"].notna()]
        if len(fast) < WINDOW:
            continue
        pitch_type, base = main_fastball(fast, baselines, int(pitcher_id))
        fast = fast[fast["pitch_type"] == pitch_type]
        fast = fast[same_pitch(fast["start_speed"])]
        now_mph = fast["start_speed"].rolling(WINDOW).mean()
        now_in = fast["movement_in"].rolling(WINDOW).mean()
        met: dict[str, pd.Series] = {}
        facts: dict[str, dict[str, Any]] = {}
        if base is not None:
            season_mph = float(base["baseline_speed_mph"])
            met[LIGHT] = now_mph <= season_mph - LIGHT_MPH
            facts[LIGHT] = {"usual_mph": season_mph}
            season_in = float(base["baseline_movement_in"])
            usual_in = expected_movement(season_in, dair_pct or 0.0, coef)
            met[FLAT] = now_in <= usual_in - FLAT_IN
            facts[FLAT] = {"usual_in": season_in, "air_in": usual_in - season_in}
        if len(fast) >= FIRST + WINDOW:
            start_mph = float(fast["start_speed"].iloc[:FIRST].mean())
            later = pd.Series(range(len(fast)), index=fast.index) >= FIRST + WINDOW - 1
            met[FADING] = later & (now_mph <= start_mph - FADING_MPH)
            facts[FADING] = {"start_mph": start_mph}
        when = {rule: hits.idxmax() for rule, hits in met.items() if hits.any()}
        if FADING in when and when.get(LIGHT) == when[FADING]:
            del when[LIGHT]  # one drop in speed, one message
        for rule, at in when.items():
            row = fast.loc[at]
            found.append(Alert(
                game_pk=int(row["game_pk"]), pitcher_id=int(pitcher_id),
                pitcher_name=str(row["pitcher_name"]), rule=rule, pitch_type=pitch_type,
                half=str(row["half"]), inning=int(row["inning"]),
                pitch_count=int(row["pitch_count"]),
                time_utc=pd.Timestamp(row["start_time_utc"]),
                facts={**facts[rule], "now_mph": float(now_mph.loc[at]),
                       "now_in": float(now_in.loc[at])},
            ))
    return sorted(found, key=lambda a: a.time_utc)


def alert_text(alert: Alert, team: str) -> str:
    """The English and Spanish message for one alert."""
    name_en, name_es = _NAMES[alert.pitch_type]
    f, cost = alert.facts, MLB_COST[alert.rule][0]
    half_en, half_es = ("top", "alta") if alert.half == "top" else ("bottom", "baja")
    who, count = f"{alert.pitcher_name} ({team})", alert.pitch_count
    head_en = f"{who}, {half_en} {alert.inning}, {count} pitches"
    head_es = f"{who}, {half_es} del {alert.inning}, {count} lanzamientos"
    if alert.rule == FADING:
        drop = f["start_mph"] - f["now_mph"]
        en = (f"{name_en} down {drop:.1f} mph from how he started: {f['start_mph']:.1f} for his "
              f"first {FIRST}, {f['now_mph']:.1f} for his last {WINDOW}.")
        es = (f"{name_es} {drop:.1f} mph más lenta que al empezar: {f['start_mph']:.1f} en las "
              f"primeras {FIRST}, {f['now_mph']:.1f} en las últimas {WINDOW}.")
    elif alert.rule == LIGHT:
        drop = f["usual_mph"] - f["now_mph"]
        en = (f"{name_en} {drop:.1f} mph below his season average: {f['now_mph']:.1f} for his "
              f"last {WINDOW}, usually {f['usual_mph']:.1f}.")
        es = (f"{name_es} {drop:.1f} mph por debajo de su promedio: {f['now_mph']:.1f} en las "
              f"últimas {WINDOW}, normalmente {f['usual_mph']:.1f}.")
    else:
        drop = f["usual_in"] - f["now_in"]
        en = (f"{name_en} moving {drop:.1f} in less than usual: {f['now_in']:.1f} for his last "
              f"{WINDOW}, usually {f['usual_in']:.1f}. {_air_words(f['air_in'])[0]}")
        es = (f"{name_es} con {drop:.1f} pulg. menos de movimiento: {f['now_in']:.1f} en las "
              f"últimas {WINDOW}, normalmente {f['usual_in']:.1f}. {_air_words(f['air_in'])[1]}")
    return (f"EN: {head_en}. {en[0].upper()}{en[1:]} In MLB, hitters gain about {cost} points "
            f"of wOBA when this happens.\n"
            f"ES: {head_es}. {es[0].upper()}{es[1:]} En MLB, los bateadores ganan unos {cost} "
            f"puntos de wOBA cuando esto pasa.")


def _air_words(air_in: float) -> tuple[str, str]:
    """How much of a movement loss tonight's air explains."""
    if air_in > -0.05:
        return "Tonight's air doesn't explain it.", "El aire de hoy no lo explica."
    return (f"Thin air explains {-air_in:.1f} in of that.",
            f"El aire menos denso explica {-air_in:.1f} pulg. de eso.")


def closing_text(pitches: pd.DataFrame, away: str, home: str, alerts: int) -> str:
    """One message when a game ends, so a quiet night is not mistaken for a broken job."""
    watched = int(pitches["pitcher_id"].nunique())
    lines_en, lines_es = [], []
    order = pitches.sort_values(["at_bat_index", "pitch_number"], kind="stable")
    for _, side in order.groupby("half", sort=False):
        starter = side[side["pitcher_id"] == side["pitcher_id"].iloc[0]]
        fast = starter[starter["pitch_type"].isin(FASTBALLS) & starter["start_speed"].notna()]
        if fast.empty:
            continue
        kind = fast["pitch_type"].mode().iloc[0]
        speed = fast.loc[fast["pitch_type"] == kind, "start_speed"]
        speed = speed[same_pitch(speed)]
        if len(speed) < FIRST + WINDOW:
            continue
        name = starter["pitcher_name"].iloc[0]
        first, last = speed.iloc[:FIRST].mean(), speed.iloc[-WINDOW:].mean()
        lines_en.append(f"{name}'s {_NAMES[kind][0]} went from {first:.1f} to {last:.1f} mph.")
        lines_es.append(f"{name}: {_NAMES[kind][1]} de {first:.1f} a {last:.1f} mph.")
    plural = "s" * (alerts != 1)
    en = f"{away} at {home} is over. Watched {watched} pitchers, sent {alerts} alert{plural}."
    es = f"Terminó {away} en {home}. {watched} lanzadores seguidos, {alerts} alerta{plural}."
    return f"EN: {' '.join([en, *lines_en])}\nES: {' '.join([es, *lines_es])}"
