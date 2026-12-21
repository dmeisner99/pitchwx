# AGENTS.md — Working on PitchWX

This file is the operating guide for anyone (human or coding agent) making changes to
PitchWX. Read it together with `README.md` (method and usage) and `ROADMAP.md`
(prioritized work).

## Project at a glance

PitchWX is a Python 3.11+ package plus a set of analysis scripts and Colab data-pull
notebooks. Core library code lives in `src/pitchwx/`:

- `ingest/` — Statcast (pybaseball), MLB Stats API schedule/game feed, IEM METARs
- `weather/` — air density, field-relative wind, standard observation format, pitch join
- `analysis.py` — movement-vs-density statistics, clustered OLS, pooling
- `parks.py` — ballpark metadata lookup
- `data/` — `parks.csv`, `dev_parks.csv`

`scripts/` contains reproducible CLI analyses (white-paper results, wxOBA, free-agent
figures, case studies). `notebooks/*.py` are Colab cell scripts that pull data; they
contain Colab magics (`!pip`, etc.) and are not importable Python modules. `tests/`
holds the pytest suite.

**Data policy:** this repository is code only. MLB/Statcast data is for personal,
non-commercial use and must never be redistributed or committed. Downloaded MLB data
(including local pull folders), parquet files, `models/`, and script outputs are
git-ignored; keep them local.

## Install

Use Python 3.11–3.13 (CI tests 3.11, 3.12, and 3.13; 3.13 is what the current dev
container has).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `python` is unavailable in a fresh container, install Python 3 and `python3-venv`
first. All commands below assume the virtualenv is active.

## Run

Run the unit tests and linter from the repository root:

```bash
pytest -q
ruff check src tests scripts
```

`pytest` is configured in `pyproject.toml` with `testpaths = ["tests"]` and
`pythonpath = ["src"]`. The suite must stay fast and offline (currently ~5 seconds, 30+
tests); tests use synthetic data and monkeypatched HTTP, never live Statcast/IEM pulls.

Run the full CI-equivalent command:

```bash
ruff check src tests scripts && pytest -q
```

Run one test file or test while developing:

```bash
pytest tests/test_weather.py -q
pytest tests/test_analysis.py::test_recovers_known_slope -q
```

Run an analysis script (most need local data; see each script's module docstring and
the README quickstart):

```bash
python scripts/german_case_study.py
python scripts/three_park_analysis.py --data data_out --out outputs
python scripts/wxoba.py --years 2026 --data pitchwx_fa_2026 pitchwx_hits_2026 \
    --metars pitchwx_metars --out outputs
```

Scripts write CSV/TXT/parquet outputs to `--out` (default `outputs/`) and read pulled
data from `--data` (defaults vary; usually `data_out`). Pulled data comes from the Colab
notebooks in `notebooks/`; MLB data must stay out of git.

Useful sanity checks when debugging:

- `python -c "import pitchwx; from pitchwx.parks import load_parks; print(load_parks().shape)"`
- `git status --short` before and after runs that write outputs.

## Coding conventions observed in this repo

- **Python version/style.** Target Python 3.11+. Use
  `from __future__ import annotations` at the top of modules, 4-space indentation,
  double quotes, and `pathlib.Path` for filesystem paths. Keep lines <= 100 chars (ruff
  `line-length = 100`). Ruff selects `E`, `F`, `I`, `B`, `SIM`, `BLE`; run
  `ruff check src tests scripts` (formatting is not currently gated, so match nearby
  code rather than reformatting unrelated files).
- **Type hints and docstrings.** Public functions have type hints and docstrings.
  Module docstrings explain the method, inputs, outputs, and CLI usage for scripts.
  Statistical methods cite the benchmark or formula (e.g., physics slope ≈ 1.0, NWS
  altimeter formula, Cameron & Miller clustered SEs) and state what a result means.
- **DataFrames/numerics.** Prefer vectorized pandas/numpy operations; functions that
  transform data return copies (`df.copy()`) and avoid mutating caller inputs. Use
  snake_case column names and the standard weather columns defined in
  `weather/observations.py`. Statistics helpers live in `pitchwx.analysis`; reuse
  `clustered_ols`, `inverse_variance_pool`, and `filter_pitches` rather than writing
  new one-off regressions.
- **Scripts.** Keep `main()` with `argparse`, sensible `--data`/`--out`/`--years`
  defaults, and `if __name__ == "__main__": main()`. Scripts should print a concise
  report and write machine-readable outputs. Avoid side effects at import time; do not
  add new `sys.path.insert(...)` imports of sibling scripts — move shared logic into
  `src/pitchwx/`.
- **Tests.** Pytest-style functions named `test_*`; use `pytest.approx` for floats,
  `tmp_path` for files, and `monkeypatch` for network/global settings. Use synthetic
  data with fixed seeds; never require real MLB data or network access. When changing
  a model or formula, add a test that recovers a known synthetic effect or validates a
  documented edge case.
- **Models/statistics.** Keep random seeds explicit and reproducible (existing code
  exposes `--seed` or `SEED` constants). Preserve the distinction between headline and
  experimental results (e.g., air-only wxOBA vs. experimental wind model). If a change
  alters a published number or output schema, explain the before/after in the PR body
  and update the relevant docstrings/README.
- **Commits/PRs.** Concise, descriptive subjects (area prefix like `wxOBA:` or `Add ...`
  is common); bodies explain the method change and validation numbers. Keep generated
  outputs and pulled data out of commits. `README.md` has the high-level public
  roadmap; `ROADMAP.md` is the detailed working checklist.

## Rules (must follow)

1. **Small PRs.** One roadmap item (or one tightly scoped fix) per PR. Split refactors
   from behavior changes, and avoid drive-by reformatting. Each PR should be reviewable
   in one sitting.
2. **Never commit secrets or data.** No tokens, credentials, `.env` files, local
   absolute paths, or pulled MLB/Statcast data, parquet caches, zips, or model
   artifacts. Check `git status` and `git diff --staged` before committing; `.gitignore`
   covers the known pull and output paths, but new scripts can add new extensions, so
   verify anyway.
3. **Always run tests before committing.** Run `ruff check src tests scripts` and
   `pytest -q` before every commit/push. Do not commit with failing tests. If a command
   cannot be run in the environment (missing deps, no data), report exactly what was
   skipped and why.
4. **Keep tests offline and fast.** Do not add tests that call Statcast, MLB Stats API,
   or IEM. Mock HTTP and use synthetic fixtures; respect the existing test suite speed.
5. **Update tests and docs with behavior changes.** Bug fixes need a regression test;
   new features need at least a basic test and usage notes. Tick the matching
   `ROADMAP.md` checkbox and add a line to `CHANGELOG.md` in the same PR; update
   `README.md` if commands, outputs, or the public method change.
6. **Preserve reproducibility and compatibility.** Keep existing CLI flags, output
   filenames, and public function signatures working unless a breaking change is
   intentional and documented (figures/scripts consume those CSVs). Keep seeds and
   statistical definitions stable unless the PR explicitly changes and validates them.
7. **Respect the data policy.** MLB data is personal, non-commercial, and
   non-redistributable. Do not write pulled data outside local/ignored directories, and
   do not commit figures or outputs derived from restricted data unless already
   intended as documentation assets.

## Definition of done

- [ ] Focused diff; no unrelated changes or generated data
- [ ] New/changed behavior covered by offline tests (or existing tests updated)
- [ ] `ruff check src tests scripts` passes
- [ ] `pytest -q` passes
- [ ] Docstrings/docs updated; `ROADMAP.md` item checked off and `CHANGELOG.md` updated
- [ ] `git status` clean of secrets, pulled data, and stray outputs
