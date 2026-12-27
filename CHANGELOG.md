# Changelog

All notable changes to PitchWX are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

- Hardened `.gitignore` to exclude local pulls (`data_out/`, `pitchwx_*/`,
  `pitchwx_*.zip`, `notebooks/*.zip`) and generated outputs (`outputs/*.parquet`,
  `outputs/*.txt`, `outputs/*.png`).
- Preserve an unknown roof state (`None` / `<NA>`) instead of treating a missing MLB
  feed condition as an open roof; retractable-roof pitches remain blank without on-site
  observations. Notebook pull scripts now emit blank `roof_closed` when the condition is
  missing.
- Use `roof_closed_flag()` in the remaining analysis loaders (`game_air`,
  `movement_channel.py`, `wxoba.py`, `park_case_study.py`); unknown roof state explicitly
  falls back to outdoor conditions.
- Added `weather/match.py` and `scripts/match_pitches_to_metars.py` to match every pitch
  in the private `pitchwx-data` repo to its preceding METAR, with primary/backup station
  fallback, raw `metar_*` fields, roof handling, and offline tests.
