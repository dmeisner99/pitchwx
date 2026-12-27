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
- Added the LIDOM live pitch monitor (`scripts/lidom_live.py`, `lidom_live.yml`): Slack
  messages when a pitcher's main fastball is light, fading or flat. `live_rule_check.py`
  reproduces the MLB evidence for the rules.
- Added `dashboard/live.html`, a page to watch during a game: both pitchers, the bullpens and
  what the latest airport METAR does to each pitcher's movement. Shared page code moved to
  `dashboard/lidom-core.js`; `scripts/lidom_air_norms.py` writes the air norms it uses.
- Live page: ERA, WHIP and K/9 over each pitcher's last five outings in any league.
- Pregame workflow: starters typed in by hand no longer appear in the public Actions log.
- Live alerts and page: ignore "fastballs" 4+ mph under the pitcher's own median that night, which LIDOM's feed often mislabels; MLB evidence rerun with the same filter (light is now +18).
