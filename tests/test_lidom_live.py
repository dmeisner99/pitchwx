"""Offline tests for the live fastball alerts and the monitor loop, on synthetic pitches."""

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lidom_live as live  # noqa: E402
import live_rule_check as check  # noqa: E402

from pitchwx.lidom import alerts  # noqa: E402

START = pd.Timestamp("2026-12-27T21:00:00Z")
BASE = pd.DataFrame([{"pitcher_id": 1, "pitcher_name": "Arm One", "pitch_type": "FF",
                      "pitches": 100, "baseline_movement_in": 20.0, "baseline_speed_mph": 95.0}])


def outing(speeds, inches=None, pitcher=1, kind="FF", half="top", start=START):
    inches = inches or [20.0] * len(speeds)
    return pd.DataFrame([{
        "game_pk": 9, "pitcher_id": pitcher, "pitcher_name": f"Arm {pitcher}", "half": half,
        "inning": 1 + i // 15, "at_bat_index": i // 4, "pitch_number": i % 4 + 1,
        "pitch_type": kind, "start_speed": v, "movement_in": m,
        "start_time_utc": start + timedelta(seconds=30 * i),
    } for i, (v, m) in enumerate(zip(speeds, inches, strict=True))])


def rules(frame, base=BASE, dair=0.0):
    return [(a.rule, a.pitch_count) for a in alerts.find_alerts(frame, base, dair)]


def test_a_normal_outing_sends_nothing():
    assert rules(outing([95.2, 94.8] * 20)) == []


def test_light_needs_five_fastballs_two_mph_below_season():
    assert rules(outing([93.0] * 5)) == [("light", 5)]
    assert rules(outing([93.1] * 5)) == []
    assert rules(outing([90.0] * 4)) == []


def test_fading_compares_the_last_five_with_the_first_eight():
    assert rules(outing([95.0] * 8 + [94.9] * 6 + [93.4] * 5)) == [("fading", 19)]
    # Works without a season baseline, for pitchers new to the league.
    assert rules(outing([95.0] * 8 + [93.4] * 5, pitcher=2), pd.DataFrame()) == [("fading", 13)]


def test_changeups_labeled_as_fastballs_do_not_look_like_lost_speed():
    slow = [95.0] * 8 + [94.8, 87.0, 94.9, 88.0, 94.7, 94.8, 87.5, 94.9]
    assert rules(outing(slow)) == []
    assert alerts.same_pitch(pd.Series(slow)).sum() == len(slow) - 3
    # A real drop still counts, even with one mislabeled pitch in the middle of it.
    assert rules(outing([95.0] * 8 + [93.4, 87.0, 93.4, 93.4, 93.4, 93.4])) == [("fading", 14)]


def test_flat_fastball_allows_for_the_air():
    flat = outing([95.0] * 6, [16.9] * 6)
    assert rules(flat) == [("flat", 5)]
    assert rules(outing([95.0] * 6, [17.2] * 6)) == []
    # In 2% thinner air his usual 20 in is 19.6, so 16.9 is only 2.7 in short.
    assert rules(flat, dair=-2.0) == []


def test_each_rule_is_found_once_and_breaking_balls_are_ignored():
    assert rules(outing([92.0] * 30)) == [("light", 5)]
    assert rules(outing([80.0] * 30, kind="CU")) == []


def test_messages_read_as_sentences():
    fading, = alerts.find_alerts(outing([95.0] * 8 + [93.0] * 5, half="bottom"), pd.DataFrame())
    text = alerts.alert_text(fading, "Licey")
    assert "Arm 1 (Licey), bottom 1, 13 pitches. Four-seam down 2.0 mph" in text
    assert "95.0 for his first 8, 93.0 for his last 5" in text
    assert "baja del 1" in text and "13 points of wOBA" in text
    flat, = alerts.find_alerts(outing([95.0] * 5, [15.0] * 5), BASE, -1.5)
    assert "Thin air explains 0.3 in of that." in alerts.alert_text(flat, "Licey")
    flat, = alerts.find_alerts(outing([95.0] * 5, [15.0] * 5), BASE, 1.0)
    assert "Tonight's air doesn't explain it." in alerts.alert_text(flat, "Licey")


class FakeNight:
    """One game that is revealed pitch by pitch as a fake clock moves."""

    def __init__(self, monkeypatch, tmp_path, now, frame):
        self.now, self.frame, self.sent, self.path = now, frame, [], tmp_path / "seen.json"
        self.end = frame["start_time_utc"].max() + timedelta(minutes=2)
        self.webhook_up = True
        monkeypatch.setattr(live.statsapi, "schedule", lambda day: pd.DataFrame([{
            "game_pk": 9, "start_utc": START, "status": "In Progress", "venue_id": 3049,
            "home_team": "Tigres del Licey", "away_team": "Aguilas Cibaenas"}]))
        monkeypatch.setattr(live.statsapi, "feed", lambda pk, fields=None: {"gameData": {"status": {
            "abstractGameState": "Final" if self.now > self.end else "Live"}}})
        monkeypatch.setattr(live.pitches, "parse_feed", lambda feed: self.frame[
            self.frame["start_time_utc"] <= self.now])

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def send(self, text):
        if self.webhook_up:
            self.sent.append((self.now, text))
        return self.webhook_up

    def run(self, hours=5.25):
        day = date(2026, 12, 27)
        monitor = live.Monitor(day, live.Memory(self.path, day), BASE, self.send,
                               lambda game: 0.0, clock=lambda: self.now.to_pydatetime(),
                               sleep=self.sleep)
        return monitor.run(timedelta(hours=hours))


def test_monitor_waits_alerts_once_and_closes(monkeypatch, tmp_path):
    frame = outing([95.0] * 8 + [93.0] * 20)
    night = FakeNight(monkeypatch, tmp_path, START - timedelta(hours=3), frame)
    assert night.run() == "done"
    assert len(night.sent) == 2
    when, text = night.sent[0]
    assert "Arm 1 (Licey)" in text  # the home team pitches in the top half
    assert when - frame["start_time_utc"].iloc[12] <= timedelta(seconds=20)
    assert "Aguilas at Licey is over. Watched 1 pitchers, sent 1 alert." in night.sent[1][1]
    # A later run the same day has nothing left to do.
    assert night.run() == "done" and len(night.sent) == 2


def test_monitor_started_mid_game_skips_old_alerts(monkeypatch, tmp_path):
    frame = outing([92.0] * 60)
    night = FakeNight(monkeypatch, tmp_path, START + timedelta(minutes=20), frame)
    night.run()
    assert [("is over" in text) for _, text in night.sent] == [True]


def test_monitor_hands_over_and_the_next_run_does_not_repeat(monkeypatch, tmp_path):
    frame = outing([92.0] * 120)
    night = FakeNight(monkeypatch, tmp_path, START - timedelta(minutes=30), frame)
    assert night.run(hours=1) == "handoff"
    assert night.run(hours=1) == "done"
    assert sum("season average" in text for _, text in night.sent) == 1
    assert "sent 1 alert." in night.sent[-1][1]


def test_monitor_survives_a_feed_outage(monkeypatch, tmp_path):
    night = FakeNight(monkeypatch, tmp_path, START, outing([95.0] * 8 + [93.0] * 10))
    good, failures = live.statsapi.feed, [1, 1, 1]

    def feed(pk, fields=None):
        if failures:
            failures.pop()
            raise requests.ConnectionError("down")
        return good(pk, fields)

    monkeypatch.setattr(live.statsapi, "feed", feed)
    assert night.run() == "done" and len(night.sent) == 2


def test_public_logs_hide_messages_and_the_webhook(monkeypatch, capsys, caplog):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.slack.com/services/SECRET")
    assert live.sender(dry_run=True)("Pitcher Name") is True

    def broken(*args, **kwargs):
        raise requests.HTTPError("403 for https://hooks.slack.com/services/SECRET")

    monkeypatch.setattr(live.notify, "send_message", broken)
    assert live.sender(dry_run=False)("Pitcher Name") is False
    assert "Pitcher Name" not in capsys.readouterr().out + caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.parametrize("team, short", [
    ("Tigres del Licey", "Licey"), ("Leones del Escogido", "Escogido"),
    ("Aguilas Cibaenas", "Aguilas"), ("Estrellas Orientales", "Estrellas"),
    ("Toros del Este", "Toros"), ("Gigantes del Cibao", "Gigantes")])
def test_short_team_names(team, short):
    assert live.short_name(team) == short


def test_rule_check_recovers_a_known_cost():
    import numpy as np
    rng, rows = np.random.default_rng(1), []
    for game in range(400):
        slow = game % 2 == 0
        for i in range(24):
            tired = slow and i >= 13
            rows.append({"game_pk": game, "at_bat_number": i + 1, "pitch_number": 1,
                         "pitcher": game % 5, "batter": i % 9, "p_throws": "R", "stand": "R",
                         "pitch_type": "FF", "release_speed": 95.0 - 3.0 * (slow and i >= 8),
                         "pfx_x": 0.0, "pfx_z": 1.5, "woba_denom": 1.0,
                         "woba_value": 0.3 + 0.1 * tired + rng.normal(0, 0.05)})
    pa = check.plate_appearances(pd.DataFrame(rows), 2026)
    pa = pa[(pa["i"] >= 12)].copy()
    pa["fading"] = (pa["now_mph"] <= pa["start_mph"] - 1.5).astype(float)
    points, error, _ = check.cost(pa, "fading")
    assert points == pytest.approx(100, abs=4 * error)
