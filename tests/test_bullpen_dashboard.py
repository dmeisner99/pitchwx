"""Run the bullpen screen's JavaScript rules in Node on synthetic game logs."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "dashboard" / "bullpen.html"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def run_core(expression: str, payload=None):
    html = PAGE.read_text(encoding="utf-8")
    core = re.search(r'<script id="core">(.*?)</script>', html, re.S).group(1)
    script = f"{core}\nconst input = {json.dumps(payload)};\n" \
             f"console.log(JSON.stringify({expression}));"
    done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def person(pid, games, name="Synthetic Arm"):
    """games: (date, pitches, started, team_id[, saves, holds])."""
    splits = [{
        "date": g[0], "team": {"id": g[3]}, "league": {"id": 131},
        "game": {"gamePk": 1000 * pid + i},
        "stat": {"numberOfPitches": g[1], "gamesStarted": int(g[2]),
                 "saves": g[4] if len(g) > 4 else 0, "holds": g[5] if len(g) > 5 else 0},
    } for i, g in enumerate(games)]
    return {"id": pid, "fullName": name, "pitchHand": {"code": "R"},
            "stats": [{"splits": splits}]}


@pytest.mark.parametrize("yesterday, two_days, label", [
    (0, 0, "rested"), (0, 25, "rested"), (0, 26, "down"),
    (1, 0, "worked"), (20, 0, "worked"), (21, 0, "down"), (5, 5, "down"),
])
def test_status_rules(yesterday, two_days, label):
    assert run_core(f"statusFor({yesterday}, {two_days})") == label


def test_arm_facts_use_only_games_before_the_date():
    arm = person(1, [("2026-12-20", 10, False, 672), ("2026-12-23", 12, False, 672, 1),
                     ("2026-12-26", 18, False, 672, 0, 1), ("2026-12-27", 40, False, 672)])
    facts = run_core("armFacts(input, '2026-12-27')", arm)
    assert facts["week"] == [None, 12, None, None, 18]
    assert facts["status"] == "worked"
    assert facts["restDays"] == 0
    assert facts["usual"] == 12  # median of 10, 12, 18
    assert (facts["saves"], facts["holds"]) == (1, 1)
    assert facts["starter"] is False and facts["idle"] is False


def test_workload_follows_a_pitcher_who_changes_teams():
    arm = person(2, [("2026-12-25", 9, False, 668), ("2026-12-26", 9, False, 667)])
    assert run_core("armFacts(input, '2026-12-27').status", arm) == "down"


def test_starters_idle_arms_and_duplicate_game_rows():
    starter = person(3, [("2026-12-12", 70, True, 671), ("2026-12-18", 75, True, 671)])
    facts = run_core("armFacts(input, '2026-12-27')", starter)
    assert facts["starter"] is True and facts["restDays"] == 8
    old = person(4, [("2026-12-01", 15, False, 671)])
    assert run_core("armFacts(input, '2026-12-27').idle", old) is True
    assert run_core("armFacts(input, '2026-12-27', {}).idle", old) is False  # just drafted
    # The API can list one game under two game types; it must count once.
    twice = person(5, [("2026-12-26", 15, False, 671)])
    twice["stats"].append(twice["stats"][0])
    assert run_core("armFacts(input, '2026-12-27').week[4]", twice) == 15


def test_team_need_run_length_and_budget():
    people = [person(6, [(f"2026-11-{d:02d}", 30, False, 669) for d in range(1, 13)])]
    assert run_core("usualNeed(input, 669, '2026-12-27')", people) == 30
    assert run_core("usualNeed(input, 672, '2026-12-27')", people) == 90  # too few games
    dates = ["2026-12-27", "2026-12-28", "2026-12-29", "2026-12-30", "2027-01-02"]
    assert run_core("runLength(new Set(input), '2026-12-27')", dates) == 4
    arms = [person(7, [("2026-12-20", 16, False, 669)] * 3),
            person(8, [("2026-12-26", 25, False, 669)])]
    budget = run_core("teamBudget(input.map((p) => armFacts(p, '2026-12-27')), 80, 4)", arms)
    assert len(budget["rested"]) == 1 and len(budget["down"]) == 1
    assert budget["restedPitches"] == 16 and budget["runNeed"] == 320


def test_page_asks_for_round_robin_games_and_holds_no_keys():
    html = PAGE.read_text(encoding="utf-8")
    assert "gameType=[R,L,W]" in html  # the API's default is regular season only
    assert "DEEPSEEK" not in html and "api_key" not in html.lower()
