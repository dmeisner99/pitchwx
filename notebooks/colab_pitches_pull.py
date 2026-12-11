# pitchwx: every pitch, with movement, for the movement-channel test (2022-2026)
# Run in the SAME Colab session right after colab_wxoba_seasons_pull.py finishes:
# pybaseball's cache then already holds 2022-2025, so those seasons take minutes.
# 2026 (and any season not cached, e.g. after a runtime reset) downloads fresh, about
# 25 minutes a season. Safe to re-run: finished weeks are skipped. Each season is zipped
# and downloaded as soon as it's done.
# Output: /content/pitchwx_pitches_<year>.zip -> statcast_<year>_pitches.parquet
# MLB data is for personal, non-commercial use: keep it private, don't redistribute.

!pip -q install pybaseball pyarrow

import datetime as dt
import os
import time
import zipfile

import pandas as pd
from pybaseball import cache, statcast

YEARS = [2022, 2023, 2024, 2025, 2026]
WINDOW = {2022: ("2022-04-07", "2022-10-05"), 2023: ("2023-03-30", "2023-10-01"),
          2024: ("2024-03-20", "2024-09-30"), 2025: ("2025-03-18", "2025-09-28"),
          2026: ("2026-03-20", "2026-10-01")}
COLUMNS = ["game_pk", "game_date", "game_type", "home_team", "away_team", "inning",
           "inning_topbot", "at_bat_number", "pitch_number", "pitcher", "batter", "player_name",
           "p_throws", "stand", "balls", "strikes", "pitch_type", "release_speed",
           "release_spin_rate", "spin_axis", "release_extension", "pfx_x", "pfx_z", "plate_x",
           "plate_z", "zone", "sz_top", "sz_bot", "vx0", "vy0", "vz0", "ax", "ay", "az",
           "description", "events", "bb_type", "launch_speed", "launch_angle", "hc_x", "hc_y",
           "woba_value", "woba_denom", "delta_run_exp"]
cache.enable()

for year in YEARS:
    out = f"/content/pitchwx_pitches_{year}"
    os.makedirs(f"{out}/weeks", exist_ok=True)
    start, end = (dt.date.fromisoformat(x) for x in WINDOW[year])
    d = start
    while d <= end:
        e = min(d + dt.timedelta(days=6), end)
        path = f"{out}/weeks/p_{d:%Y%m%d}.parquet"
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
                df = df[df["game_type"] == "R"]
                df = df[[c for c in COLUMNS if c in df.columns]]
            df.to_parquet(path, index=False)
            print(f"  {year} {d} to {e}: {len(df):,} pitches")
        d = e + dt.timedelta(days=1)
    p = pd.concat([pd.read_parquet(f"{out}/weeks/{f}") for f in sorted(os.listdir(f"{out}/weeks"))],
                  ignore_index=True).drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    p.to_parquet(f"{out}/statcast_{year}_pitches.parquet", index=False)
    zpath = f"/content/pitchwx_pitches_{year}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(f"{out}/statcast_{year}_pitches.parquet", f"statcast_{year}_pitches.parquet")
    print(f"=== {year}: {len(p):,} pitches -> {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB)")
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("Download it from the Files panel on the left.")
