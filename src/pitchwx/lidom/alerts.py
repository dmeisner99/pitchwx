"""Live-bullpen alert rules and de-duplication (Phase 3 stub).

Phase 0 defines the Alert shape and thresholds; the rolling-window rules are
implemented in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALERT_THRESHOLDS = {
    "window_pitches": 5,
    "stuff_fade_movement_pct": 8.0,
    "stuff_fade_velocity_mph": 1.0,
    "air_not_arm_expectation_pct": 3.0,
    "velocity_drop_mph": 1.5,
}

RULE_STUFF_FADING = "stuff_fading"
RULE_AIR_NOT_ARM = "air_not_arm"
RULE_VELOCITY_DROP = "velocity_drop"


@dataclass(frozen=True)
class Alert:
    """One alert for a pitcher and rule, with the facts behind it."""

    game_pk: int
    pitcher_id: int
    pitcher_name: str | None
    pitch_type: str
    rule: str
    inning: int
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def dedupe_key(self) -> tuple[int, int, str, str, int]:
        return (self.game_pk, self.pitcher_id, self.pitch_type, self.rule, self.inning)


def evaluate_window(
    game_pk: int,
    pitcher_id: int,
    pitcher_name: str | None,
    pitch_type: str,
    inning: int,
    window: list[dict[str, Any]],
    expectation: dict[str, Any] | None = None,
) -> list[Alert]:
    """Evaluate alert rules for one pitcher x pitch type rolling window.

    Phase 0 stub: no alerts until Phase 3 adds the live monitor rules.
    """
    return []
