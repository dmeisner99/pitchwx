# PitchWX Roadmap

**Goal.** PitchWX is a weather-aware pitching decision toolkit for MLB front-office
analysts, pitching coaches, and public baseball analysts. It joins pitch-level Statcast
data to ballpark air density and field-relative wind (from on-site instruments or airport
METARs) to measure how each pitcher's arsenal responds to the air, then turns those
sensitivities into weather-adjusted evaluation (wxOBA and per-pitch movement models),
starter/rotation planning from forecasts, and live bullpen decisions from on-site
observations.

**How to use this file.** Work from top to bottom within each section. One checkbox is
intended to be one focused PR that fits in a single work session; split an item rather
than letting a PR grow. Tag items as `[feature]`, `[bug]`, `[tech debt]`, `[tests]`, or
`[ci]`. Check an item off in the same PR that ships it, and keep the public summary in
`README.md` aligned. See `AGENTS.md` for setup, test, and PR rules.

## Now — correctness, data safety, and foundations

- [x] `[bug]` Harden `.gitignore` for local data and derived artifacts: add `data_out/`,
  `pitchwx_*/`, `pitchwx_*.zip`, `notebooks/*.zip`, `outputs/*.parquet`,
  `outputs/*.txt`, and `outputs/*.png` so pulled MLB data and script outputs are never
  committed by accident.
- [x] `[bug]` Preserve an unknown roof state instead of treating it as open. In
  `ingest/gamefeed.py`, `game_context()` returns `roof_closed=False` when
  `weather.condition` is missing; CSV loaders in `three_park_analysis.py`,
  `coors_check.py`, and `two_park_analysis.py` also turn missing values into `False`.
  Return a missing/unknown marker, keep retractable-roof pitches blank in
  `weather/join.py` unless on-site data exists, and add tests for the unknown case.
- [x] `[bug]` Preserve unknown roof states in the remaining analysis loaders:
  replace `.eq("true")` parsing in `fa_2026_analysis.game_air`, `movement_channel.py`,
  `wxoba.py`, and `park_case_study.py` with `parse_roof_closed()`, and define the
  unknown-roof policy for indoor humidity and park-state labels (unknown falls back to
  outdoor).
- [ ] `[bug]` Guard `wxoba.py` against `--reps 1` (uncertainty columns become `NaN` via
  `ddof=1`, and `stability()` splits replicates in half). Validate `--reps >= 2` or skip
  uncertainty output with a clear message; add a CLI/unit test.
- [ ] `[bug]` Make `analysis.clustered_ols()` fail clearly (or fall back to `pinv`) when
  `X.T @ X` is singular or there are fewer than two clusters, instead of raising a raw
  `LinAlgError`/division by zero; add edge-case tests.
- [ ] `[bug]` Fix the stale header in `notebooks/colab_hit_locations_2026.py` (it points
  to `scripts/weather_woba_2026.py --hits`; the entry point is now `scripts/wxoba.py
  --data ...`) and audit the other notebook headers for outdated commands.
- [ ] `[bug]` Support Canadian METAR stations (Toronto `CYTZ`) in `ingest/metar.py` by
  passing the correct IEM network or handling the station identifier; add a mocked fetch
  test and update the note in `parks.csv`.
- [ ] `[tech debt]` Move shared loading helpers (`find`, `load_metars`, `game_air`) out
  of `scripts/fa_2026_analysis.py` into `src/pitchwx/` and update `wxoba.py`,
  `movement_channel.py`, and tests to import the package instead of adding `scripts/`
  to `sys.path`.
- [ ] `[tech debt]` Extract the wxOBA model core (`Design`, `fit`, `wind_components`,
  `baseline_weather`, `ensemble`) from `scripts/wxoba.py` into a package module, leaving
  the script as a thin argparse/report CLI; update `tests/test_wxoba.py` to import from
  `pitchwx`.
- [ ] `[tech debt]` Remove duplicated analysis helpers: `add_deviations` in
  `scripts/park_case_study.py`, the repeated `SWINGS`/`WHIFFS`/`CSW` sets across
  `analysis.py`, `fa_2026_analysis.py`, and `movement_channel.py`, and park metadata
  hardcoded in `two_park_analysis.py`/`three_park_analysis.py` where `parks.csv` is the
  source of truth.
- [ ] `[feature]` Fill `cf_bearing_deg` in `src/pitchwx/data/parks.csv` for every park
  (currently all blank, so wind components are `NaN` unless the game feed supplies a
  bearing) using game-feed values or verified bearings; add a test that open-air parks
  have a bearing and document the fallback behavior.
- [ ] `[tests]` Add offline unit tests for uncovered weather/join edge cases:
  `observations.prefer_onsite()` gaps and outside-span filling, `approx_pitch_time()`,
  `attach_weather()` observation tolerance, and retractable-roof handling.
- [ ] `[tests]` Add synthetic-data tests for `fa_2026_analysis` pure helpers
  (`predicted_change`, `find_moves`, `outcome_rates`, `game_air` fallback without METARs
  or under a closed roof) before refactoring them.
- [ ] `[ci]` Add `pytest-cov` with a coverage report/threshold and pip caching in
  `.github/workflows/ci.yml`; keep the existing Python 3.11/3.12/3.13 matrix and ruff
  check.
- [ ] `[tech debt]` Add a lightweight input-schema validator for the columns each pipeline
  expects from Statcast, `game_details_*.csv`, `metars_*.csv`, and hit-location files, so
  missing pull outputs fail with an actionable error instead of a deep `KeyError`.
- [x] `[feature]` Add `scripts/match_pitches_to_metars.py` (backed by
  `weather/match.py`) to match every pitch in the private `pitchwx-data` repo to its
  preceding METAR, with primary/backup station fallback, raw `metar_*` columns, roof
  handling, and synthetic/CLI tests.

## Next — sensitivity models, data pipeline, and first decision tools

- [ ] `[feature]` Add a shared HTTP helper with timeouts, retry/backoff, and basic rate
  limiting for MLB Stats API and IEM requests; use it in `ingest/schedule.py`,
  `ingest/gamefeed.py`, and `ingest/metar.py`; test retries with monkeypatched responses.
- [ ] `[feature]` Build a local data-acquisition CLI for game details and METARs with
  resume/skip behavior, replacing manual Colab downloads for those inputs; write only to
  ignored local directories and add a mocked test.
- [ ] `[feature]` Extend the acquisition CLI to pull Statcast pitch/plate-appearance files
  and hit locations by season in chunks, with progress reporting and resumable caches.
- [ ] `[feature]` Add a `pitchwx` console entry point with subcommands for the stable
  analysis/fetch workflows, keeping existing scripts working as thin wrappers.
- [ ] `[feature]` Document and validate the pooled 2022–2026 wxOBA run: consolidated
  checks, calibration by density decile, split-half stability, and a synthetic
  multi-season regression test for the loader and baseline.
- [ ] `[feature]` Prototype a physics-informed carry model for wxOBA (exit velocity, launch
  angle, spray, air density, wind) in a package module with unit tests against known
  ball-flight relationships.
- [ ] `[feature]` Benchmark the physics-informed wxOBA carry adjustment against the
  current gradient-boosted model on 2022–2026 data; document the comparison and choose
  the headline model.
- [ ] `[feature]` Add a league-wide sensitivity study driver that iterates
  `dev_parks.csv`, computes same-month density slopes by pitch type, and inverse-variance
  pools results; start with a synthetic fixture test for the pooling/reporting logic.
- [ ] `[feature]` Run the league-wide sensitivity study across the development parks and
  write a report/figures with park-by-park and pooled estimates.
- [ ] `[feature]` Promote the empirical-Bayes shrinkage logic from
  `reliever_sensitivity.py` into a reusable per-pitcher, pitch-type sensitivity model in
  `src/pitchwx/` with a fit/predict API and synthetic recovery tests.
- [ ] `[feature]` Add model persistence for fitted sensitivity tables (save/load with
  version and metadata under the ignored `models/` directory) plus round-trip tests.
- [ ] `[feature]` Model wind sensitivity for pitch movement using the field-relative
  components (`wind_out_mph`, `wind_cross_mph`, `wind_pitch_axis_mph`); separate density
  from wind and validate the wind term on T-Mobile Park's roof natural experiment.
- [ ] `[feature]` Add a forecast ingestion client (hourly temperature, dew point,
  pressure, wind at first pitch), normalized to the standard weather format, with caching
  and mocked tests.
- [ ] `[feature]` Add a forecast-to-game-air adapter that maps forecast times to ballpark
  elevation, roof state, and orientation, with tests for roof-open/closed and time-zone
  boundaries.
- [ ] `[feature]` Build rotation planner v0: probable starters + schedule/rest days +
  forecast air + pitcher sensitivity table -> ranked start options for the next series,
  with a synthetic end-to-end test.
- [ ] `[feature]` Build bullpen engine v0: in-game state (inning, score, runners, pitch
  count, available relievers) + current on-site weather + sensitivities -> ranked bullpen
  recommendations, with synthetic tests.
- [ ] `[feature]` Build live on-site observation mode: tail/poll an on-site CSV or feed,
  convert to the standard observation schema, update `prefer_onsite()`, and handle stale
  readings and dropouts; test with temporary files.
- [ ] `[feature]` Add matchup model v0: batter/pitch-type weather interactions (whiff,
  contact, run value) estimated with shrinkage toward league priors, with tests and a
  descriptive report.
- [ ] `[feature]` Add an evaluation/backtest harness for 2023–2025 decisions (run value,
  leverage, calibration) to score sensitivity-model and bullpen recommendations before
  replaying real games.

## Later — full decision systems and hardening

- [ ] `[feature]` Build a fatigue model from rest days, pitch counts, and velocity/spin
  decline, and feed it into the rotation planner and bullpen engine.
- [ ] `[feature]` Add a win-probability and leverage model, then use expected run-value
  impact to rank decisions rather than raw sensitivity alone.
- [ ] `[feature]` Complete the 2023–2025 bullpen decision replay using the backtest
  harness and publish calibration/decision-value results.
- [ ] `[feature]` Expand the rotation planner to multi-day optimization coupling starter
  rest, travel, bullpen availability, and forecast uncertainty.
- [x] `[feature]` Ship a live page and Slack alerts for LIDOM games (`dashboard/live.html`,
  `scripts/lidom_live.py`).
- [ ] `[feature]` Ship a live dashboard/API and alerting for in-game bullpen decisions
  using on-site observations and forecast updates.
- [ ] `[feature]` Extend the matchup model to a hierarchical batter/pitcher model and
  lineup/pitch-mix recommendations.
- [ ] `[feature]` Support richer on-site instrument ingestion beyond CSV (Kestrel export
  variants, serial/API feeds), including QC checks and calibration.
- [ ] `[tech debt]` Add static type checking (mypy or pyright) for `src/pitchwx` (and
  incrementally `scripts/`) and stricter, incremental ruff rules.
- [ ] `[tech debt]` Add dependency pinning/lockfiles and recorded environment metadata so
  published analyses are reproducible.
- [ ] `[tech debt]` Profile and optimize the multi-season wxOBA/movement-channel pipelines
  (incremental caching, parallel replicates, lower peak memory) while keeping results
  identical.
- [ ] `[tech debt]` Add pre-commit hooks for ruff and pytest-fast, plus CI checks for
  notebook hygiene and docs links.
- [ ] `[tech debt]` Improve ballpark metadata accuracy (exact elevations, station
  distances, bearings, roof-state history, Canadian station networks) and validate it
  against the MLB game feed.
- [ ] `[docs]` Add reproducible report-generation commands that turn script outputs into
  the README/white-paper tables and figures without manual steps.
