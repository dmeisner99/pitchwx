"""Guardrails for local data and generated outputs that must never be committed."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

IGNORED = [
    "data/statcast_2026.parquet",
    "data_out/col_all_2023_2026_pitches.csv",
    "pitchwx_metars_2025/metars_2025.csv",
    "pitchwx_fa_2026/statcast_2026_regular_season.parquet",
    "pitchwx_fa_2026.zip",
    "notebooks/pitchwx_fa_2026.zip",
    "outputs/pitcher_screen_2026.csv",
    "outputs/wxoba_balls.parquet",
    "outputs/wxoba_checks.txt",
    "outputs/movement_channel.txt",
    "outputs/fig1_league_air.png",
    "models/pitcher_sensitivities.parquet",
]

TRACKED = [
    "src/pitchwx/analysis.py",
    "scripts/wxoba.py",
    "tests/test_weather.py",
    "notebooks/colab_metar_pull.py",
    "ROADMAP.md",
    "AGENTS.md",
]


def _git_check_ignore(path: str) -> int:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git checkout required to verify .gitignore rules")
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "--", path],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode in {0, 1}, f"git check-ignore failed for {path}"
    return result.returncode


@pytest.mark.parametrize("path", IGNORED)
def test_local_data_and_outputs_are_ignored(path):
    assert _git_check_ignore(path) == 0, f"{path} should be git-ignored"


@pytest.mark.parametrize("path", TRACKED)
def test_source_and_docs_are_not_ignored(path):
    assert _git_check_ignore(path) == 1, f"{path} should remain trackable"
