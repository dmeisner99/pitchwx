# pitchwx LIDOM implementation instructions

These instructions capture the verified context and constraints for the LIDOM (Dominican
Professional Baseball League) work. Reuse existing pitchwx modules instead of duplicating them.

## 1. What already exists

- `src/pitchwx/ingest/schedule.py` — `fetch_schedule(start, end)`; previously hard-coded
  `sportId=1` (now accepts `sport_id`, `league_id`, `game_types`, `hydrate` with MLB defaults).
- `src/pitchwx/ingest/gamefeed.py` — `FEED_URL`, `fetch_feed(game_pk, fields=None)`,
  `game_context(feed)`, `pitch_times(feed)`.
- `src/pitchwx/ingest/metar.py` — `fetch_metars(station, start, end)` from the Iowa
  Environmental Mesonet (IEM) archive; `cache_season(...)`.
- `src/pitchwx/weather/density.py` — `density_from_metar(temp_f, dewpoint_f, altimeter_inhg,
  elevation_ft)`, `station_pressure_hpa`, `air_density`, `density_ratio`.
- `src/pitchwx/weather/wind.py` — `field_components(wind_from_deg, speed_mph,
  cf_bearing_deg)` -> `(out, cross, pitch-axis)` mph.
- `src/pitchwx/weather/observations.py`, `join.py` — METAR -> park observations,
  pitch-time joins.
- `src/pitchwx/data/parks.csv` (MLB parks: `home_team, first_season, last_season, park,
  station, elevation_ft, cf_bearing_deg, roof, notes`) and `src/pitchwx/parks.py`.
- `scripts/movement_channel.py` — within pitcher x pitch type x season test of movement vs
  air density. Pooled MLB 2022-2026 result: +1.00% movement per 1% denser air (SE 0.02);
  pressure-only part +1.25%. Use 1.00 as the default prior, configurable.
- `scripts/wxoba.py` — weather-adjusted wOBA (not needed for LIDOM yet).
- `.github/workflows/ci.yml` — lint + tests on Python 3.11/3.12/3.13. Style: ruff, line
  length 100, rules `E,F,I,B,SIM,BLE`.

## 2. Verified data facts (checked 2026-12-23; code must still handle missing fields)

### MLB Stats API (https://statsapi.mlb.com)

LIDOM is `sportId=17` (Winter Leagues), `leagueId=131` ("Liga de Beisbol Dominicano").
Schedule: `GET /api/v1/schedule?sportId=17&leagueId=131&date=YYYY-MM-DD&hydrate=venue,weather,probablePitcher`.
Each game has `gamePk`, `gameDate` (UTC), `status.detailedState`, `venue.id`, and MLB's
weather `{condition, temp (F as string), wind (like "7 mph, Out To LF")}`. Regular-season
games are `gameType` `"R"`; the 2026-27 round robin is `"L"` and starts 2026-12-27. Recent
first pitches were 21:00 and 23:15 UTC.

Live feed: `GET /api/v1.1/game/{gamePk}/feed/live`. A `fields=` query parameter trims it
(one game: 923 KB full vs 25 KB trimmed, identical values).

Incremental updates: `GET /api/v1.1/game/{gamePk}/feed/live/timestamps` (timecodes like
`20261222_220004`) and `GET /api/v1.1/game/{gamePk}/feed/live/diffPatch?startTimecode=....`
The response is either a JSON-patch list or a full feed object (observed when the client is
far behind) — handle both; on any doubt, refetch the full feed. `metaData.wait` (seconds;
observed 10) is the server's requested poll interval: never poll faster.

Pitch tracking is present at all five LIDOM parks (98-100% of pitches in seven checked
games): `playEvents[i].isPitch`, `pitchNumber`, `startTime`, `details.code` /
`details.type.code` (pitch type), `pitchData.startSpeed`, `pitchData.extension`,
`pitchData.breaks.{spinRate, spinDirection, breakHorizontal, breakVerticalInduced}`,
`pitchData.coordinates.{x0,y0,z0,vX0,vY0,vZ0,aX,aY,aZ,pX,pZ}`,
`pitchData.strikeZoneTop/Bottom`. Batted balls: `hitData.{launchSpeed, launchAngle,
totalDistance}` (~96% present).

Movement units: `breakVerticalInduced` (inches) = Statcast `pfx_z` x 12, and
`breakHorizontal` (inches) = -(Statcast `pfx_x` x 12) (sign flipped; checked on MLB game
823930). Use these two for movement: `movement_in = hypot(breakHorizontal,
breakVerticalInduced)`. Do not use `coordinates.pfxX/pfxZ`; they use a different definition.

ABS challenges appear as `reviewDetails` with `reviewType == "MJ"`, `isOverturned`,
`challengeTeamId`. Challenges on a plate appearance's final pitch are stored on the play
(`allPlays[i].reviewDetails`), not on the pitch event; attach those to the play's last
pitch. The recorded `details.code` is the call after the challenge (original = flipped if
overturned).

In MLB 2026 the ABS zone is 17 in wide at the plate's midpoint, top/bottom from the
batter's height, and a pitch is a strike if any part of the ball touches the zone. The
feed's pX/pZ are at the front of the plate; project to the midpoint (y = 17/24 ft) from the
trajectory (`y0, vY0, aY`, etc.) before judging calls. Ball radius 1.45 in. Treat LIDOM's
zone definition as an assumption in config until confirmed.

Venue records (IDs below) have no elevation, coordinates or center-field bearing. These
must come from a config file the owner fills in by hand.

The Stats API answered a fetch from a page on another origin, so a static web page can read
it directly. aviationweather.gov did not (no CORS), so METARs must be fetched server-side.

### LIDOM parks

| venueId | Park | City | Home team(s) | Primary METAR | Backup |
| --- | --- | --- | --- | --- | --- |
| 3049 | Estadio Quisqueya Juan Marichal | Santo Domingo | Tigres del Licey, Leones del Escogido | MDJB | MDSD |
| 3051 | Estadio Cibao | Santiago | Águilas Cibaeñas | MDST | — |
| 3054 | Estadio Tetelo Vargas | San Pedro de Macorís | Estrellas Orientales | MDSD | MDLR |
| 3055 | Estadio Francisco Micheli | La Romana | Toros del Este | MDLR | MDSD |
| 3057 | Estadio Julián Javier | San Francisco de Macorís | Gigantes del Cibao | MDST | MDCY |

Station distances are rough; San Pedro de Macorís and San Francisco de Macorís are about
40 km from the nearest airport. All five are open-air.

### Weather

Live: `GET https://aviationweather.gov/api/data/metar?ids=MDJB,MDSD,MDST,MDLR,MDCY&format=json&hours=3`
-> hourly reports with `icaoId`, `reportTime` (UTC), `temp` and `dewp` (C), `altim`
(hPa; convert: `inHg = hPa / 33.8639`), `wdir` (deg, may be `"VRB"`), `wspd` (kt).
History: IEM network `DO__ASOS` (MDJB, MDSD, MDST, MDLR, MDCY, MDPC, ...) via the existing
`fetch_metars`.

### DeepSeek API

OpenAI-compatible: `from openai import OpenAI; OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
base_url="https://api.deepseek.com")`, `client.chat.completions.create(model=...,
messages=[...])`. Model name from env `DEEPSEEK_MODEL`, default `deepseek-flash`
(DeepSeek's docs list `deepseek-flash` and `deepseek-v4-pro`; names change, so never
hard-code them elsewhere).

## 3. Hard constraints

- **MLB data terms.** Stats API responses state: "Use of any content on this page
  acknowledges agreement to the terms posted here
  http://gdx.mlb.com/components/copyright.txt", which permit only individual,
  non-commercial, non-bulk use. Therefore:
  - Never commit Stats API data (feeds, pitch tables, parquet) to the repo, GitHub Pages,
    releases, or public Actions artifacts. Data goes to a directory set by env
    `PITCHWX_DATA_DIR` (default `./data_private/`, which must be in `.gitignore`).
  - Test fixtures must be synthetic JSON that mimics the feed structure (a few plays, a
    few pitches), written by hand in `tests/fixtures/`.
  - The browser dashboard fetches Stats API data in the viewer's own browser; the site
    serves only code and METAR-derived weather (NOAA data, public).
  - Add a "Data sources and terms" section to the README with links to each source and
    this restriction.
- No secrets in code or logs. Keys come from env (`DEEPSEEK_API_KEY`, `ALERT_WEBHOOK_URL`).
  Never send the DeepSeek key to the browser.
- No network in tests. Mock HTTP (e.g., `responses` or a fake session) and the DeepSeek
  client. Add new dependencies under an optional extra
  `[project.optional-dependencies] live = ["openai>=1.40", ...]`; keep the core install
  unchanged.
- Be polite to the API. Live polling >= `metaData.wait` seconds per game (default 10);
  backfill <= 2 requests/second with retries and backoff; send a descriptive User-Agent.
- Don't invent facts. Park elevations, coordinates and bearings stay null until the owner
  fills them in; code that needs them must stop with a clear message naming the missing
  field. DeepSeek text may only use numbers passed to it (see §5).
- Post-game only for ABS. ABS analysis is for after games; nothing here feeds the dugout
  during a game.
- Times are stored in UTC; display Dominican times as `America/Santo_Domingo`.
- Small, readable functions with docstrings in plain language; type hints; no notebooks in
  `src/`.

## 4. Shared design

```
src/pitchwx/lidom/
  __init__.py
  config.py        # loads src/pitchwx/data/lidom_parks.csv; LIDOM ids (sport 17, league 131)
  statsapi.py      # schedule(date), feed(pk, fields=None), timestamps(pk), diff(pk, since) with full-feed fallback
  pitches.py       # feed -> tidy DataFrame (one row per pitch; schema below); challenges incl. play-level reviews
  weather.py       # live METARs (aviationweather), hPa->inHg, per-park air density at a time, park norms
  expectation.py   # per pitcher x pitch type baseline + air adjustment (coefficient from config, default 1.00)
  alerts.py        # alert rules, de-duplication, alert dataclass
  narrate.py       # DeepSeek wrapper with grounding check and template fallback
  notify.py        # webhook sender (Discord/Slack-compatible JSON), dry-run printer
src/pitchwx/data/lidom_parks.csv   # venue_id, park, city, teams, station, backup_station, elevation_ft, home_lat, home_lon, cf_bearing_deg, roof, notes
```

Tidy pitch schema (`pitches.py`): `game_pk, game_date_utc, venue_id, inning, half,
at_bat_index, pitch_number, start_time_utc, pitcher_id, pitcher_name, batter_id, stand,
p_throws, balls, strikes, pitch_type, call_code, start_speed, extension, spin_rate,
spin_direction, break_h_in, ivb_in, movement_in, x0, y0, z0, vx0, vy0, vz0, ax, ay, az,
px, pz, sz_top, sz_bot, launch_speed, launch_angle, total_distance, abs_challenged,
abs_overturned, abs_challenger_side`.

Air density per game: weather at first pitch from the park's primary station (nearest
report within 90 minutes; else backup; else MLB's `weather.temp` with the station's
pressure), using `density_from_metar` with the park's `elevation_ft`. `dair_pct =` density
vs that park's norm (mean of its games so far this season from the backfill; until 10 games
exist, the mean of IEM reports at its usual game hour over the last three seasons).

Air-adjusted expectation for a pitcher's pitch type:
`expected_movement = baseline_movement * (1 + coef * dair_pct / 100)`, where the baseline is
his mean `movement_in` for that pitch type in this LIDOM season (min 25 pitches; otherwise
no expectation). Velocity expectation = his mean `start_speed` (no air adjustment).

## 5. DeepSeek usage (narrate.py)

Input is a JSON object of already-computed facts (park, times, numbers with units). The
model writes 2-5 short sentences in English and in Spanish.

System prompt (keep in code, version it): use only the facts given; never add numbers,
names or causes that aren't in the input; say "about" for rounded numbers; no betting or
injury claims; plain baseball language.

`temperature 0.2`, `max_tokens <= 400`, `timeout 20 s`, 2 retries.

Grounding check: extract every number in the output; each must match a number in the input
(after rounding to the input's precision) or be a simple unit conversion listed in the
input. On failure, or any API error, fall back to a deterministic template string. Log
which path was used.

Cost guard: env `DEEPSEEK_DAILY_CALL_LIMIT` (default 200); cache identical inputs for the
day.
