# pitchwx: airport weather (METARs) for every MLB park, one season at a time
# Set SEASON below, paste into one Colab cell and run. Safe to re-run: stations already
# downloaded for that season are skipped.
# Output: /content/pitchwx_metars_<SEASON>.zip (the --metars input for fa_2026_analysis.py)
#
# What it pulls
#   Every routine and special METAR from late March to October 1 for the airport
#   nearest each park, plus a backup station, from the Iowa Environmental Mesonet's
#   archive of National Weather Service observations (public-domain U.S. government
#   data; Environment Canada data for Toronto). Fields: temperature, dew point,
#   relative humidity, altimeter setting, sea-level pressure, wind.

import io
import os
import time
import zipfile

import pandas as pd
import requests

SEASON = 2026                            # 2025 for the leavers test's "before" games
DATES = {2025: ("2025-03-15", "2025-10-01"), 2026: ("2026-03-20", "2026-10-01")}
START, END = DATES[SEASON]                 # end date is included
OUT = f"/content/pitchwx_metars_{SEASON}"
os.makedirs(f"{OUT}/stations", exist_ok=True)
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ["tmpf", "dwpf", "relh", "alti", "mslp", "drct", "sknt", "gust"]

# venue (as MLB's game feed names it) -> (nearest station, backup station)
VENUES = {
    "American Family Field": ("MKE", "MWC"),
    "Angel Stadium": ("FUL", "SNA"),
    "Busch Stadium": ("CPS", "STL"),
    "Chase Field": ("PHX", "DVT"),
    "Citi Field": ("LGA", "JFK"),
    "Citizens Bank Park": ("PHL", "PNE"),
    "Comerica Park": ("DET", "DTW"),
    "Coors Field": ("BKF", "APA"),
    "Daikin Park": ("HOU", "IAH"),
    "Dodger Stadium": ("BUR", "CQT"),              # 2025 name
    "George M. Steinbrenner Field": ("TPA", "PIE"),  # Rays' 2025 home
    "Fenway Park": ("BOS", "OWD"),
    "Globe Life Field": ("GKY", "DAL"),
    "Great American Ball Park": ("LUK", "CVG"),
    "Kauffman Stadium": ("MKC", "MCI"),
    "Nationals Park": ("DCA", "ADW"),
    "Oracle Park": ("SFO", "OAK"),
    "Oriole Park at Camden Yards": ("DMH", "BWI"),
    "PNC Park": ("AGC", "PIT"),
    "Petco Park": ("SAN", "NZY"),
    "Progressive Field": ("BKL", "CLE"),
    "Rate Field": ("MDW", "ORD"),
    "Rogers Centre": ("CYTZ", "CYYZ"),
    "Sutter Health Park": ("SAC", "SMF"),
    "T-Mobile Park": ("BFI", "SEA"),
    "Target Field": ("MSP", "STP"),
    "Tropicana Field": ("SPG", "PIE"),
    "Truist Park": ("FTY", "PDK"),
    "UNIQLO Field at Dodger Stadium": ("BUR", "CQT"),  # CQT returned no 2026 data
    "Wrigley Field": ("MDW", "ORD"),
    "Yankee Stadium": ("LGA", "JFK"),
    "loanDepot park": ("MIA", "TMB"),
}


def fetch(station: str) -> pd.DataFrame:
    """All METARs for one station; IEM's end date is exclusive, so ask for one more day."""
    end = (pd.Timestamp(END) + pd.Timedelta(days=1))
    start = pd.Timestamp(START)
    params = [
        ("station", station), ("tz", "Etc/UTC"), ("format", "onlycomma"),
        ("latlon", "no"), ("elev", "yes"), ("missing", "M"), ("trace", "T"),
        ("direct", "no"), ("report_type", "3"), ("report_type", "4"),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
    ] + [("data", f) for f in FIELDS]
    for attempt in range(5):
        try:
            r = requests.get(IEM_URL, params=params, timeout=180)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), na_values=["M", "T"])
            return df
        except (requests.RequestException, pd.errors.ParserError) as e:
            wait = 10 * (attempt + 1)
            print(f"  {station}: {e}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"{station}: gave up after 5 tries")


stations = sorted({s for pair in VENUES.values() for s in pair})
print(f"{len(stations)} stations, {START} to {END}")
for st in stations:
    path = f"{OUT}/stations/{st}.csv"
    if os.path.exists(path):
        print(f"{st}: already downloaded")
        continue
    df = fetch(st)
    df.to_csv(path, index=False)
    alti_ok = df["alti"].notna().mean() if len(df) else 0
    dew_ok = df["dwpf"].notna().mean() if len(df) else 0
    print(f"{st}: {len(df):,} obs, altimeter present {alti_ok:.0%}, dew point present {dew_ok:.0%}")
    time.sleep(2)  # be polite to the IEM server

frames = [pd.read_csv(f"{OUT}/stations/{st}.csv") for st in stations]
allobs = pd.concat([f for f in frames if len(f)], ignore_index=True)
allobs.to_csv(f"{OUT}/metars_{SEASON}.csv", index=False)
pd.DataFrame([{"venue_name": v, "station": a, "backup_station": b} for v, (a, b) in VENUES.items()]
             ).to_csv(f"{OUT}/venue_stations_{SEASON}.csv", index=False)

empty = [st for st, f in zip(stations, frames, strict=True) if len(f) == 0]
if empty:
    print("No data returned for:", ", ".join(empty), "(the backup station covers these venues)")

zpath = f"/content/pitchwx_metars_{SEASON}.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/metars_{SEASON}.csv", f"metars_{SEASON}.csv")
    z.write(f"{OUT}/venue_stations_{SEASON}.csv", f"venue_stations_{SEASON}.csv")
print(f"Done: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB, {len(allobs):,} observations). "
      "Download it for the analysis.")
