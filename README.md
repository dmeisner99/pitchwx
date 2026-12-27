# pitchwx

**Weather-aware pitching decisions.** pitchwx measures how air density and wind change each pitcher's arsenal, then uses that to inform starter planning and bullpen choices.

Most public weather work in baseball is about batted balls: how far a fly ball carries on a hot night. Pitches are affected too. Magnus force scales with air density, so a curveball thrown into cool, dense sea-level air breaks a few percent more than the same pitch on a hot night, and noticeably less at Coors Field, where the air is about 80% as dense. pitchwx quantifies that pitcher by pitcher and pitch by pitch.

> Status: early development (offseason 2026–27). The data pipeline and weather layer work; the models and decision engines are next.

## How it works

1. **Observations.** In production, weather comes from an instrument at the ballpark: a Kestrel meter or a fixed station run by a forecaster on site. For development and backfill, it comes from airport METARs via the Iowa Environmental Mesonet. Both feed one standard format ([`weather/observations.py`](src/pitchwx/weather/observations.py)), and on-site data takes priority wherever it exists.
2. **Weather layer.** Each pitch gets the air density at the field (temperature, pressure and humidity) and the wind split into components relative to the park's orientation.
3. **Sensitivity models.** For each pitcher and pitch type, pitchwx estimates how movement and results change with density and wind, shrunk toward league norms.
4. **Decision engines** *(planned).* A rotation planner that uses forecasts, and a live bullpen engine that uses on-site observations.

## Development parks

Models are built first on open-air parks with a high-quality airport station nearby, one per U.S. climate regime ([`dev_parks.csv`](src/pitchwx/data/dev_parks.csv)):

| Regime | Park | Station |
| --- | --- | --- |
| Marine Pacific | Oakland Coliseum (2015–2024) | KOAK |
| Mediterranean coastal | Petco Park | KSAN |
| Northeast coastal | Citi Field | KLGA |
| Mid-Atlantic humid | Nationals Park | KDCA |
| Great Lakes lakefront | Progressive Field | KBKL |
| Ohio Valley continental | Great American Ball Park | KLUK |
| High altitude | Coors Field | KBKF |
| Gulf subtropical | Steinbrenner Field (2025) | KTPA |
| Plains continental | Kauffman Stadium | KMKC |
| Northeast coastal (Bronx) | Yankee Stadium | KLGA |
| Pacific Northwest marine | T-Mobile Park | KBFI |

Yankee Stadium, Citi Field and T-Mobile Park are the featured case studies. T-Mobile Park's roof covers the field but doesn't enclose the park, so the air is the same with the roof open or closed while the wind is blocked when it's closed: a natural experiment for separating density from wind.

Station distances and park elevations in `parks.csv` are approximate; the white-paper scripts list each park's elevation at the top of the script, and the free-agent analysis uses the elevation in MLB's game feed. Center-field bearings in `parks.csv` are blank, so wind components come from the game feed's `cf_bearing_deg` (pass `games=` to `attach_weather`). Coors Field's nearest good station is the farthest away of the set, so it's the first park where an on-site instrument would pay off.

## Quickstart

```bash
git clone https://github.com/dmeisner99/pitchwx && cd pitchwx
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

# Case study: Domingo Germán's 2023 curveball vs. air density, including his
# June 28 perfect game in Oakland. Downloads data on first run.
python scripts/german_case_study.py

# Reproduce the white paper's results from your own data pull
# (see the data files listed at the top of each script).
python scripts/three_park_analysis.py --data data_out --out outputs  # main results
python scripts/coors_check.py --data data_out --out outputs          # Coors vs. road
python scripts/reliever_sensitivity.py --data data_out --out outputs       # per-reliever, Coors
python scripts/reliever_sensitivity_home.py --data data_out --out outputs  # per-reliever, home parks
python scripts/two_park_analysis.py --data data_out --out outputs    # earlier version

# Free agents and thin air (2026 league-wide pull from notebooks/colab_fa_2026_pull.py)
python scripts/fa_2026_analysis.py --season pitchwx_fa_2026 --data data_out --out outputs \
    --metars pitchwx_metars   # unzipped output of notebooks/colab_metar_pull.py
python scripts/fa_2026_figures.py --out outputs --fonts fonts  # PNG figures (Barlow, OFL)

# wxOBA: wOBA with each ball in play's day-to-day weather luck removed. 2026 needs the
# two pulls above plus notebooks/colab_hit_locations_2026.py; 2022-2025 come from
# notebooks/colab_wxoba_seasons_pull.py (one zip per season).
python scripts/wxoba.py --years 2026 --data pitchwx_fa_2026 pitchwx_hits_2026 \
    --metars pitchwx_metars --out outputs
python scripts/wxoba.py --years 2022 2023 2024 2025 2026 --data pitchwx_wxoba_20* \
    pitchwx_fa_2026 pitchwx_hits_2026 --metars pitchwx_metars --out outputs
# Each ball is compared with its park's weather in its own season. The five-season run takes
# about 75 minutes on two cores; --wind-reps 0 skips the experimental wind model (about half).

# Movement channel: do whiffs, strikeouts and walks move with air density, within pitcher
# and pitch type, with density split into its temperature, pressure and humidity parts?
# Every pitch for 2022-2026 comes from notebooks/colab_pitches_pull.py.
python scripts/movement_channel.py --years 2022 2023 2024 2025 2026 \
    --data pitchwx_pitches_20* pitchwx_wxoba_20* pitchwx_fa_2026 --metars pitchwx_metars --out outputs

# Park case studies: every pitch at one park vs. that night's air density.
python scripts/park_case_study.py --team NYY --seasons 2023 2024 2025
python scripts/park_case_study.py --team SEA --seasons 2023 2024 2025

# Match every pitch in the private pitchwx-data repo to its corresponding METAR:
python scripts/match_pitches_to_metars.py --data ../pitchwx-data --out outputs
```

### Google Colab

[`notebooks/fetch_game_details_colab.ipynb`](notebooks/fetch_game_details_colab.ipynb) fetches first-pitch times, field orientation and roof state for the games in your pitch CSVs. Open it in Colab from GitHub (File > Open notebook > GitHub, then search `dmeisner99/pitchwx`). [`notebooks/colab_fa_2026_pull.py`](notebooks/colab_fa_2026_pull.py) pulls every 2026 regular-season pitch and game detail for the free-agent analysis. [`notebooks/colab_hit_locations_2026.py`](notebooks/colab_hit_locations_2026.py) pulls hit coordinates and player names for wxOBA, and [`notebooks/colab_wxoba_seasons_pull.py`](notebooks/colab_wxoba_seasons_pull.py) pulls everything wxOBA needs for 2022-2025, and [`notebooks/colab_pitches_pull.py`](notebooks/colab_pitches_pull.py) pulls every pitch for the movement-channel test.

## LIDOM (Dominican Winter League)

pitchwx supports LIDOM games through the MLB Stats API (`sportId=17`, `leagueId=131`)
and airport METARs:

- **Foundations (`src/pitchwx/lidom/`).** LIDOM park config (`config.py`), Stats API
  schedule/feed/trimmed feed/incremental diff helpers (`statsapi.py`), live feed to
  tidy pitch table with movement and ABS reviews (`pitches.py`), live METARs and park
  air density (`weather.py`), air-adjusted pitch expectations (`expectation.py`), and
  grounded bilingual narration with a template fallback (`narrate.py`).
- **Park setup.** Fill in `elevation_ft`, `home_lat`, `home_lon` and `cf_bearing_deg` in
  [`src/pitchwx/data/lidom_parks.csv`](src/pitchwx/data/lidom_parks.csv). Those fields
  ship blank on purpose; code that needs one stops with an error naming the missing
  field. All five parks are open-air. Primary and backup airport METAR stations are
  listed per park (some are about 40 km from the nearest airport).
- **Environment variables.** `PITCHWX_DATA_DIR` (default `./data_private/`, git-ignored)
  is the only place Stats API data is written. `DEEPSEEK_API_KEY` and
  `ALERT_WEBHOOK_URL` come from the environment; optional `DEEPSEEK_MODEL` (default
  `deepseek-flash`) and `PITCHWX_MOVEMENT_COEF` (default `1.00`, movement percent per
  1% denser air). Never commit data, `.env`, or secrets.
- **Optional live extra.** Install `pip install -e ".[live]"` to add the OpenAI client
  used by DeepSeek narration. The deterministic template works without it, and no key
  or data is needed for offline tests.

A JSON-formatted narration is written from already-computed numbers only; a grounding
check rejects any output number not present in the input, falling back to a template.

### Season backfill and movement test

Build the private 2026-27 dataset (raw feeds are cached gzipped for resumability; METARs
come from the IEM archive and are cached per station; feeds and data stay under
`PITCHWX_DATA_DIR` and are never committed):

```bash
export PITCHWX_DATA_DIR=~/pitchwx_data_private
pip install -e ".[live]"
python scripts/lidom_backfill.py --season 2026
python scripts/lidom_movement.py --season 2026
```

`lidom_backfill.py` accepts `--start`, `--end`, `--out`, `--refresh-weather` and
`--refetch`. It writes `lidom_pitches_<season>.parquet` (with `air_segment`),
`lidom_games_<season>.parquet` (game metadata and first pitch), and
`lidom_game_air_<season>.parquet` (one row per game x air segment, with matched METAR
air density and `dair_pct` per park), plus the raw feeds under `raw/` and METAR caches
under `metars/`. Suspended games are split into air segments at any gap over three
hours so each segment gets its own weather. `lidom_movement.py` runs the same within
pitcher x pitch-type fixed-effects regression as `movement_channel.py`, joins pitches
to game air on `game_pk` and `air_segment`, and prints the LIDOM movement coefficient
next to MLB's +1.00 +/- 0.02, writing `lidom_movement_<season>.txt`.

The `.github/workflows/lidom_backfill.yml` workflow runs nightly during the season
(10:17 UTC, October–February) and on demand (season and end date only). Storage
options:

- **Private data repository (required for scheduled runs):** set repository variable
  `PITCHWX_DATA_REPO` and secret `PITCHWX_DATA_TOKEN`. The workflow restores `<out>`
  (including `raw/`, so existing games are never refetched) before the backfill and
  pushes `<out>` back afterwards. If either is missing, the scheduled run prints a
  warning and stops before fetching anything.
  LIDOM data lives on its own `lidom-data` branch there, as one commit replaced each night
  (`scripts/lidom_data_store.sh`). The job never writes to that repo's main branch, so it
  can be a repo that already holds other data.
- **Private repository artifact:** a private repository also uploads `<out>` excluding
  `raw/` as a 30-day Actions artifact. Public repositories never upload an artifact.
- Configure repository secrets `DEEPSEEK_API_KEY` and `ALERT_WEBHOOK_URL` (and optional
  variable `DEEPSEEK_MODEL`) for later phases; the backfill itself needs no secrets.

The backfill uses airport station elevation as a provisional fallback when
`lidom_parks.csv` has no `elevation_ft` (warning once per park); fill in the park values
before treating absolute air density as final.

### Pregame air report

Each game's report goes out about 80 minutes before first pitch. GitHub starts scheduled
jobs late and skips some, so the workflow does not rely on the clock: any run on a game
day waits for the right time, sends each game once and remembers what it sent. It has
hourly chances to start (10:13–22:13 UTC, October–February) plus one after each backfill,
and starts a fresh run itself when a game is more than about five hours away.

To send reports right away, run the workflow by hand with `all` ticked or with starters
filled in, or use `--all` on the command line. Those are extra messages; the automatic
report still goes out.

```bash
export PITCHWX_DATA_DIR=~/pitchwx_data_private
python scripts/lidom_backfill.py --season 2026
python scripts/lidom_pregame.py --date 2026-12-27 --all --dry-run
```

The Stats API publishes no probable starters for LIDOM (none in 150 games this season).
Type them in when they are announced, on the command line or in the workflow's
`starters` box: `--starters "Aguilas=Luis Pena; Estrellas=Trevor Bauer"`. Without them
the report gives the air, the wind and the expected change in movement for any pitcher.

Set `ALERT_WEBHOOK_URL` to send each game's English and Spanish report to a private
Discord- or Slack-compatible webhook. `DEEPSEEK_API_KEY` is optional: without it,
the grounded deterministic template is used. `DEEPSEEK_MODEL` defaults to
`deepseek-flash`. In GitHub Actions, report text and player names are never written
to public logs; only game counts, send counts, narration paths and warnings are
logged. The workflow never pushes the private data repository.

### Live pitch monitor

`scripts/lidom_live.py` follows the day's LIDOM games (about 20 seconds between checks) and
sends a short English and Spanish message when a pitcher's main fastball meets a rule:

| Rule | Last five fastballs | What it cost MLB pitchers, 2022-2026 |
| --- | --- | --- |
| Light | 2.0+ mph slower than his season average | +18 wOBA points (SE 5.5) |
| Fading | 1.5+ mph slower than his first eight tonight | +13 (SE 3.7) |
| Flat | 3.0+ in less movement than his season average in this air | +19 (SE 4.4) |

The costs come from 907,626 MLB plate appearances with the same pitcher, pitch count, times
through the order and batter quality (`scripts/live_rule_check.py`). They are averages from
MLB, not proof of an injury or a promise about the next hitter. Losing movement during a game
and missing the zone showed no clear cost, so they are not alerts. In this season's LIDOM
games the rules would have fired about once a game (137 alerts in 150 games).

A fastball 4+ mph under the pitcher's own median so far that night is left out. LIDOM's live
feed sometimes labels a changeup as a fastball: 3% of its fastballs are that slow, against
0.1% in MLB, and one or two in five can look like lost speed. Each rule is sent once per pitcher, and a
closing message says how many pitchers were watched.

The `LIDOM live pitch monitor` workflow waits for first pitch, follows every game to the last
out and starts a fresh run before GitHub's six-hour limit. Its public logs hold no names or
numbers.

```bash
python scripts/lidom_live.py --date 2026-12-27 --dry-run
```

### Live page

`dashboard/live.html` is the page to keep open during a game
(https://dmeisner99.github.io/pitchwx/dashboard/live.html). For the game you pick it shows:

- both pitchers: every main fastball's speed tonight, each pitch type against his season, and
  the same light, fading and flat flags as the Slack messages;
- the air: the latest airport METAR against a usual game at that park, and what it does to
  each pitcher's movement compared with the air he has thrown in this season, in inches;
- each bullpen: who is rested, worked yesterday or is likely down, without anyone already used
  tonight;
- each pitcher's ERA, WHIP and K/9 over his last five outings in any league, with an asterisk
  and the league when they were not all in MLB. K/9 was chosen because, across 84,061 MLB
  outings in 2022-2026, it said more about the next outing than WHIP, walks or pitches per
  inning. Five outings is a small sample: one bad night can double a reliever's ERA.

It refreshes every 15 seconds during a game and runs entirely in the viewer's browser: game
data from the MLB Stats API and METARs from Iowa State University's Iowa Environmental
Mesonet. The first visit reads up to 24 recent games to learn how much each pitcher's pitches
move and keeps only the averages, in that browser. `dashboard/lidom-air.json` holds each
game's air density, which comes from METARs; refresh it with
`python scripts/lidom_air_norms.py --season 2026`. `dashboard/lidom-core.js` holds the rules
both pages share.

The air effect is real but small: density at LIDOM games stayed within about 3% of average
this season, or about 0.6 inches on a pitch that moves 20.

### Bullpen budget screen

`dashboard/bullpen.html` shows which relievers each LIDOM team can lean on for a given
game day: pitches thrown in each of the last five days, an availability label, and whether
one normal outing from every rested reliever covers the games coming up. Starters are
listed with their rest, because the Stats API publishes no probable starters for LIDOM.

It is one file with no build step and needs no keys or stored data. The viewer's browser
asks the MLB Stats API for the schedule, rosters and pitcher game logs (about 13 small
requests for a two-game day). Open the file in a browser, or add `?date=2026-12-27`.

The labels follow how LIDOM managers used regular relievers in 150 regular-season games
through December 22, 2026 (4,385 cases where a reliever who had pitched in the past two
weeks was on the game roster):

| Label | Rule | Used that day |
| --- | --- | --- |
| Rested | everyone else | 38% (1,227 of 3,249) |
| Worked yesterday | 20 pitches or fewer yesterday | 25% (190 of 769) |
| Likely down | pitched two days in a row, 21+ yesterday, or 26+ two days ago | 7% (25 of 367) |

These describe usage, not health: warm-ups, travel and soreness are not in the data.
MLB files the pitches of a resumed suspended game under the original date, so the page
warns when one was finished in the last five days.

## Data sources and terms

This repository contains **code only**. Do not commit downloaded game data or secrets.

- **MLB Stats API** (`https://statsapi.mlb.com`) — schedules, live game feeds, pitch
  tracking and ABS review details. Responses state: *"Use of any content on this page
  acknowledges agreement to the terms posted here
  http://gdx.mlb.com/components/copyright.txt"*. Those terms allow only individual,
  non-commercial, non-bulk use and prohibit redistribution. Never commit Stats API data
  to the repo, GitHub Pages, releases, or public Actions artifacts; store it under
  `PITCHWX_DATA_DIR` (default `./data_private/`, git-ignored).
- **Statcast / Baseball Savant** via [pybaseball](https://github.com/jldbc/pybaseball) —
  same personal, non-commercial restriction; `/data/` is git-ignored.
- **Aviation Weather Center** (`https://aviationweather.gov/api/data/metar`) and the
  **Iowa Environmental Mesonet** (`https://mesonet.agron.iastate.edu/request/download.phtml`)
  — public U.S. National Weather Service / NOAA METAR observations. Live
  aviationweather.gov requests have no CORS headers, so fetch METARs server-side.
- **DeepSeek API** (`https://api.deepseek.com`) — optional plain-language narration of
  numbers pitchwx computed; the API key stays server-side in `DEEPSEEK_API_KEY`.

## Layout

```
src/pitchwx/
  ingest/     statcast.py, schedule.py and gamefeed.py (MLB Stats API), metar.py (IEM)
  weather/    density.py, wind.py, observations.py, join.py, match.py
  lidom/      config.py, statsapi.py, pitches.py, weather.py, expectation.py,
              alerts.py, narrate.py, notify.py
  data/       parks.csv, dev_parks.csv, lidom_parks.csv
  analysis.py   movement-vs-density statistics (baselines, clustered OLS, pooling)
  fixed_effects.py   within-FE OLS with game-clustered standard errors
  parks.py
scripts/      three_park_analysis.py, coors_check.py, reliever_sensitivity.py,
              reliever_sensitivity_home.py, two_park_analysis.py, fa_2026_analysis.py,
              fa_2026_figures.py, wxoba.py, movement_channel.py,
              german_case_study.py, park_case_study.py, fetch_game_details.py,
              lidom_backfill.py, lidom_movement.py, lidom_pregame.py, lidom_live.py,
              lidom_air_norms.py, live_rule_check.py,
              match_pitches_to_metars.py
tests/
```

## Roadmap

- [x] Air density and field-relative wind from METARs or on-site instruments
- [x] Pitch-to-weather join, with per-pitch timestamps, field orientation and roof state from the MLB game feed
- [x] Two-park study: Yankee Stadium and T-Mobile Park, 2023–2026
- [x] Three-park study (adds Citi Field) with same-month baselines
- [x] Coors check: Rockies pitchers at Coors vs. their own road games
- [x] Per-reliever sensitivity with a placebo-calibrated test (Coors and home parks)
- [x] Free-agent analysis: league air screen and the Rockies leavers test (2025–2026)
- [x] wxOBA: wOBA with day-to-day air density (and, experimentally, wind) removed from each ball in play, with per-player uncertainty ranges (2026)
- [ ] wxOBA pooled over 2022-2026; a physics-informed carry model for the air adjustment
- [ ] League-wide sensitivity study across the development parks
- [ ] Matchup, fatigue and win-probability models
- [ ] Bullpen engine and 2023–2025 decision replay
- [ ] Rotation planner using forecasts
- [ ] Live mode with an on-site observation feed

## License

Copyright 2026 Dylan Meisner. Licensed under Apache 2.0; see [LICENSE](LICENSE).
