# pitchwx — 2026 hit locations and player names, for the weather-adjusted wOBA prototype
# Paste into one Colab cell and run. Safe to re-run: finished weeks are skipped.
# Output: /content/pitchwx_hits_2026.zip  (input for scripts/weather_woba_2026.py --hits)
#
# What it pulls
#   1. Every 2026 regular-season ball in play from Statcast (week by week, via pybaseball),
#      keeping only the keys and where the ball went: hc_x, hc_y (hit coordinates) and
#      hit_location (the fielder who first touched it)
#   2. Names for every batter and pitcher in that file (Chadwick register, via pybaseball)
# MLB data is for personal, non-commercial use: keep it private, don't redistribute.

!pip -q install pybaseball pyarrow

import os, time, zipfile, datetime as dt
import pandas as pd
from pybaseball import statcast, playerid_reverse_lookup, cache

cache.enable()
OUT = "/content/pitchwx_hits_2026"
os.makedirs(f"{OUT}/weeks", exist_ok=True)

KEYS = ["game_pk", "at_bat_number", "pitch_number", "batter", "pitcher"]
KEEP = KEYS + ["hc_x", "hc_y", "hit_location"]

# ---------- 1. Balls in play, one week at a time ----------
start, end = dt.date(2026, 3, 20), dt.date(2026, 10, 1)
d = start
while d <= end:
    e = min(d + dt.timedelta(days=6), end)
    path = f"{OUT}/weeks/hits_{d:%Y%m%d}.parquet"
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
            df = df[(df["game_type"] == "R") & (df["description"] == "hit_into_play")]
            df = df[[c for c in KEEP if c in df.columns]]
        df.to_parquet(path, index=False)
        print(f"{d} to {e}: {len(df):,} balls in play")
    d = e + dt.timedelta(days=1)

hits = pd.concat([pd.read_parquet(f"{OUT}/weeks/{f}") for f in sorted(os.listdir(f"{OUT}/weeks"))],
                 ignore_index=True)
hits = hits.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
hits.to_parquet(f"{OUT}/hit_locations_2026.parquet", index=False)
print(f"Balls in play: {len(hits):,}; with hit coordinates: {hits.hc_x.notna().sum():,}")

# ---------- 2. Player names ----------
ids = sorted(set(hits.batter.dropna().astype(int)) | set(hits.pitcher.dropna().astype(int)))
names = playerid_reverse_lookup(ids, key_type="mlbam")
names = names.rename(columns={"key_mlbam": "mlbam_id"})
names["name"] = names.name_last.str.title() + ", " + names.name_first.str.title()
names = names[["mlbam_id", "name"]].drop_duplicates("mlbam_id")
names.to_csv(f"{OUT}/player_names_2026.csv", index=False)
print(f"Names found for {len(names):,} of {len(ids):,} players")

# ---------- 3. Zip and download ----------
zpath = "/content/pitchwx_hits_2026.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/hit_locations_2026.parquet", "hit_locations_2026.parquet")
    z.write(f"{OUT}/player_names_2026.csv", "player_names_2026.csv")
print(f"Done: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")
try:
    from google.colab import files
    files.download(zpath)
except Exception:
    print("Download it from the Files panel on the left.")
