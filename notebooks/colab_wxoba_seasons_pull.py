# pitchwx: extra seasons for wxOBA (2022-2025)
# Paste into one Colab cell and run. Safe to re-run: finished weeks, games and stations
# are skipped. Each season is zipped and downloaded as soon as it's done, so a disconnect
# never costs more than the season in progress. Expect roughly 45 minutes per season.
# Output: /content/pitchwx_wxoba_<year>.zip for each year in YEARS
#   statcast_<year>_pa.parquet    every plate-appearance-ending pitch, with hit coordinates
#   game_details_<year>.csv       venue, elevation, roof, MLB temperature and wind, first pitch
#   metars_<year>.csv, venue_stations_<year>.csv   airport weather (Iowa Environmental Mesonet)
#   player_names_<year>.csv       names (Chadwick Bureau register, via pybaseball)
# MLB data is for personal, non-commercial use: keep it private, don't redistribute.
# Starts in 2022, the first season with humidors in every park.

!pip -q install pybaseball pyarrow

import datetime as dt
import io
import os
import time
import zipfile

import pandas as pd
import requests
from pybaseball import cache, playerid_reverse_lookup, statcast

YEARS = [2022, 2023, 2024, 2025]
WINDOW = {2022: ("2022-04-07", "2022-10-05"), 2023: ("2023-03-30", "2023-10-01"),
          2024: ("2024-03-20", "2024-09-30"), 2025: ("2025-03-18", "2025-09-28")}
COLUMNS = ["game_pk", "game_date", "game_type", "home_team", "away_team", "inning",
           "inning_topbot", "at_bat_number", "pitch_number", "pitcher", "batter", "player_name",
           "p_throws", "stand", "description", "events", "bb_type", "launch_speed",
           "launch_angle", "hit_distance_sc", "hc_x", "hc_y", "estimated_woba_using_speedangle",
           "woba_value", "woba_denom"]
FEED = "https://statsapi.mlb.com/api/v1.1/game/{pk}/feed/live"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_FIELDS = ["tmpf", "dwpf", "relh", "alti", "mslp", "drct", "sknt", "gust"]

# venue (as MLB's game feed names it) -> (nearest airport, backup airport)
VENUES = {
    "American Family Field": ("MKE", "MWC"), "Angel Stadium": ("FUL", "SNA"),
    "Busch Stadium": ("CPS", "STL"), "Chase Field": ("PHX", "DVT"),
    "Citi Field": ("LGA", "JFK"), "Citizens Bank Park": ("PHL", "PNE"),
    "Comerica Park": ("DET", "DTW"), "Coors Field": ("BKF", "APA"),
    "Daikin Park": ("HOU", "IAH"), "Minute Maid Park": ("HOU", "IAH"),
    "Dodger Stadium": ("BUR", "CQT"), "UNIQLO Field at Dodger Stadium": ("BUR", "CQT"),
    "George M. Steinbrenner Field": ("TPA", "PIE"), "Tropicana Field": ("SPG", "PIE"),
    "Fenway Park": ("BOS", "OWD"), "Globe Life Field": ("GKY", "DAL"),
    "Great American Ball Park": ("LUK", "CVG"), "Kauffman Stadium": ("MKC", "MCI"),
    "Nationals Park": ("DCA", "ADW"), "Oracle Park": ("SFO", "OAK"),
    "Oakland Coliseum": ("OAK", "HWD"), "RingCentral Coliseum": ("OAK", "HWD"),
    "Oriole Park at Camden Yards": ("DMH", "BWI"), "PNC Park": ("AGC", "PIT"),
    "Petco Park": ("SAN", "NZY"), "Progressive Field": ("BKL", "CLE"),
    "Rate Field": ("MDW", "ORD"), "Guaranteed Rate Field": ("MDW", "ORD"),
    "Rogers Centre": ("CYTZ", "CYYZ"), "Sutter Health Park": ("SAC", "SMF"),
    "T-Mobile Park": ("BFI", "SEA"), "Target Field": ("MSP", "STP"),
    "Truist Park": ("FTY", "PDK"), "Wrigley Field": ("MDW", "ORD"),
    "Yankee Stadium": ("LGA", "JFK"), "loanDepot park": ("MIA", "TMB"),
}
cache.enable()


def pull_statcast(year, out):
    start, end = (dt.date.fromisoformat(x) for x in WINDOW[year])
    os.makedirs(f"{out}/weeks", exist_ok=True)
    d = start
    while d <= end:
        e = min(d + dt.timedelta(days=6), end)
        path = f"{out}/weeks/pa_{d:%Y%m%d}.parquet"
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
                df = df[(df["game_type"] == "R") & df["events"].notna()]
                df = df[[c for c in COLUMNS if c in df.columns]]
            df.to_parquet(path, index=False)
            print(f"  {d} to {e}: {len(df):,} plate appearances")
        d = e + dt.timedelta(days=1)
    pa = pd.concat([pd.read_parquet(f"{out}/weeks/{f}") for f in sorted(os.listdir(f"{out}/weeks"))],
                   ignore_index=True).drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    pa.to_parquet(f"{out}/statcast_{year}_pa.parquet", index=False)
    return pa


def first_pitch(feed):
    for play in feed.get("liveData", {}).get("plays", {}).get("allPlays", []):
        for ev in play.get("playEvents", []):
            if ev.get("isPitch") and ev.get("startTime"):
                return ev["startTime"]
    return feed.get("gameData", {}).get("datetime", {}).get("dateTime")


def pull_games(year, out, game_pks):
    path = f"{out}/game_details_{year}.csv"
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["game_pk"])
    todo = sorted(set(game_pks) - set(done.game_pk))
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
            "game_pk": int(pk), "game_date": gd.get("datetime", {}).get("officialDate"),
            "venue_id": venue.get("id"), "venue_name": venue.get("name"),
            "venue_elevation_ft": venue.get("location", {}).get("elevation"),
            "cf_bearing_deg": venue.get("location", {}).get("azimuthAngle"),
            "roof_type": venue.get("fieldInfo", {}).get("roofType"),
            "mlb_weather_condition": cond, "mlb_temp_f": wx.get("temp"),
            "mlb_wind": wx.get("wind"), "roof_closed": cond.lower() in {"roof closed", "dome"},
            "first_pitch_utc": first_pitch(feed)})
        if i % 100 == 0:  # save progress so a disconnect doesn't lose it
            pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
            print(f"  games {i}/{len(todo)}")
        time.sleep(0.2)
    games = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("game_pk")
    games.to_csv(path, index=False)
    return games


def fetch_station(station, start, end):
    """All METARs for one station; IEM's end date is exclusive, so ask for one more day."""
    s, e = pd.Timestamp(start) - pd.Timedelta(days=1), pd.Timestamp(end) + pd.Timedelta(days=2)
    params = [("station", station), ("tz", "Etc/UTC"), ("format", "onlycomma"),
              ("latlon", "no"), ("elev", "yes"), ("missing", "M"), ("trace", "T"),
              ("direct", "no"), ("report_type", "3"), ("report_type", "4"),
              ("year1", s.year), ("month1", s.month), ("day1", s.day),
              ("year2", e.year), ("month2", e.month), ("day2", e.day)]
    params += [("data", f) for f in IEM_FIELDS]
    for attempt in range(5):
        try:
            r = requests.get(IEM_URL, params=params, timeout=180)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text), na_values=["M", "T"])
        except (requests.RequestException, pd.errors.ParserError) as exc:
            print(f"  {station}: {exc}; retrying in {10 * (attempt + 1)}s")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{station}: gave up after 5 tries")


def pull_metars(year, out, games):
    venues = sorted(games.venue_name.dropna().unique())
    missing = [v for v in venues if v not in VENUES]
    if missing:
        print("  no airport listed for (neutral sites are fine to skip):", ", ".join(missing))
    used = {v: VENUES[v] for v in venues if v in VENUES}
    os.makedirs(f"{out}/stations", exist_ok=True)
    frames = []
    for st in sorted({s for pair in used.values() for s in pair}):
        path = f"{out}/stations/{st}.csv"
        if not os.path.exists(path):
            fetch_station(st, *WINDOW[year]).to_csv(path, index=False)
            time.sleep(2)  # be polite to the IEM server
        f = pd.read_csv(path)
        print(f"  {st}: {len(f):,} observations")
        if len(f):
            frames.append(f)
    pd.concat(frames, ignore_index=True).to_csv(f"{out}/metars_{year}.csv", index=False)
    pd.DataFrame([{"venue_name": v, "station": a, "backup_station": b}
                  for v, (a, b) in used.items()]).to_csv(f"{out}/venue_stations_{year}.csv",
                                                         index=False)


def pull_names(year, out, pa):
    ids = sorted(set(pa.batter.dropna().astype(int)) | set(pa.pitcher.dropna().astype(int)))
    n = playerid_reverse_lookup(ids, key_type="mlbam").rename(columns={"key_mlbam": "mlbam_id"})
    n["name"] = n.name_last.str.title() + ", " + n.name_first.str.title()
    n[["mlbam_id", "name"]].drop_duplicates("mlbam_id").to_csv(
        f"{out}/player_names_{year}.csv", index=False)


for year in YEARS:
    out = f"/content/pitchwx_wxoba_{year}"
    os.makedirs(out, exist_ok=True)
    print(f"=== {year}: Statcast")
    pa = pull_statcast(year, out)
    print(f"=== {year}: {len(pa):,} plate appearances in {pa.game_pk.nunique():,} games; game details")
    games = pull_games(year, out, pa.game_pk.unique())
    print(f"=== {year}: {len(games):,} games; airport weather")
    pull_metars(year, out, games)
    print(f"=== {year}: player names")
    pull_names(year, out, pa)
    zpath = f"/content/pitchwx_wxoba_{year}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in (f"statcast_{year}_pa.parquet", f"game_details_{year}.csv",
                     f"metars_{year}.csv", f"venue_stations_{year}.csv",
                     f"player_names_{year}.csv"):
            z.write(f"{out}/{name}", name)
    print(f"=== {year} done: {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB)")
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("Download it from the Files panel on the left.")
