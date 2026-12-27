# pitchwx — 2026 league-wide pull for the free-agent pitcher analysis
# Paste into one Colab cell and run. Safe to re-run: finished chunks are skipped.
# Output: /content/pitchwx_fa_2026.zip  (input for scripts/fa_2026_analysis.py)
#
# What it pulls
#   1. Every 2026 regular-season Statcast pitch (week by week, via pybaseball)
#   2. One row per 2026 game from the MLB Stats API: venue, elevation, roof state,
#      MLB's game-time temperature and wind, first-pitch time
# MLB data is for personal, non-commercial use: keep it private, don't redistribute.

!pip -q install pybaseball pyarrow

import os, time, zipfile, datetime as dt
import pandas as pd, requests
from pybaseball import statcast, cache

cache.enable()
OUT = "/content/pitchwx_fa_2026"
os.makedirs(f"{OUT}/weeks", exist_ok=True)

COLUMNS = [
    "game_pk", "game_date", "game_type", "home_team", "away_team", "inning", "inning_topbot",
    "at_bat_number", "pitch_number", "pitcher", "batter", "player_name", "p_throws", "stand",
    "pitch_type", "release_speed", "release_spin_rate", "spin_axis", "release_extension",
    "pfx_x", "pfx_z", "plate_x", "plate_z", "zone",
    "description", "events", "bb_type", "launch_speed", "launch_angle", "hit_distance_sc",
    "estimated_woba_using_speedangle", "woba_value", "woba_denom", "delta_run_exp",
]

# ---------- 1. Statcast, one week at a time ----------
start, end = dt.date(2026, 3, 20), dt.date(2026, 10, 1)
d = start
while d <= end:
    e = min(d + dt.timedelta(days=6), end)
    path = f"{OUT}/weeks/statcast_{d:%Y%m%d}.parquet"
    if not os.path.exists(path):
        for attempt in range(3):
            try:
                df = statcast(d.isoformat(), e.isoformat(), verbose=False)
                break
            except Exception as exc:  # network hiccups: wait and retry
                print(f"  {d}: {exc}; retrying")
                time.sleep(20)
        else:
            raise RuntimeError(f"Statcast pull failed for week starting {d}")
        if len(df):
            df = df[[c for c in COLUMNS if c in df.columns]]
            df = df[df["game_type"] == "R"]
        df.to_parquet(path, index=False)
        print(f"{d} to {e}: {len(df):,} pitches")
    d = e + dt.timedelta(days=1)

pitches = pd.concat([pd.read_parquet(f"{OUT}/weeks/{f}") for f in sorted(os.listdir(f"{OUT}/weeks"))],
                    ignore_index=True)
pitches = pitches.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
pitches.to_parquet(f"{OUT}/statcast_2026_regular_season.parquet", index=False)
print(f"Statcast: {len(pitches):,} pitches in {pitches.game_pk.nunique():,} games")

# ---------- 2. Game details from the MLB Stats API ----------
FEED = "https://statsapi.mlb.com/api/v1.1/game/{pk}/feed/live"
details_path = f"{OUT}/game_details_2026.csv"
done = pd.read_csv(details_path) if os.path.exists(details_path) else pd.DataFrame(columns=["game_pk"])
todo = sorted(set(pitches.game_pk) - set(done.game_pk))
print(f"{len(todo)} games to fetch")

def first_pitch(feed):
    for play in feed.get("liveData", {}).get("plays", {}).get("allPlays", []):
        for ev in play.get("playEvents", []):
            if ev.get("isPitch") and ev.get("startTime"):
                return ev["startTime"]
    return feed.get("gameData", {}).get("datetime", {}).get("dateTime")

rows = []
for i, pk in enumerate(todo, 1):
    try:
        feed = requests.get(FEED.format(pk=int(pk)), timeout=60).json()
    except Exception as exc:
        print(f"  {pk}: {exc}")
        continue
    gd = feed.get("gameData", {})
    venue, wx = gd.get("venue", {}), gd.get("weather", {})
    cond = (wx.get("condition") or "").strip()
    rows.append({
        "game_pk": int(pk),
        "game_date": gd.get("datetime", {}).get("officialDate"),
        "venue_id": venue.get("id"),
        "venue_name": venue.get("name"),
        "venue_elevation_ft": venue.get("location", {}).get("elevation"),
        "cf_bearing_deg": venue.get("location", {}).get("azimuthAngle"),
        "roof_type": venue.get("fieldInfo", {}).get("roofType"),
        "mlb_weather_condition": cond,
        "mlb_temp_f": wx.get("temp"),
        "mlb_wind": wx.get("wind"),
        "roof_closed": cond.lower() in {"roof closed", "dome"} if cond else None,
        "first_pitch_utc": first_pitch(feed),
    })
    if i % 100 == 0:  # save progress so a disconnect doesn't lose it
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(details_path, index=False)
        print(f"  {i}/{len(todo)}")
    time.sleep(0.2)

games = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("game_pk")
games.to_csv(details_path, index=False)
print(f"Game details: {len(games):,} games, {games.venue_name.nunique()} venues")

# ---------- 3. Zip for upload ----------
zpath = "/content/pitchwx_fa_2026.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/statcast_2026_regular_season.parquet", "statcast_2026_regular_season.parquet")
    z.write(details_path, "game_details_2026.csv")
print(f"Done: {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB). Download it and unzip it next to the repo.")
