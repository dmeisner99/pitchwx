# pitchwx: extra seasons for wxOBA (2022-2025)
# Paste into one Colab cell and run. Safe to re-run: finished seasons, weeks, games and
# stations are skipped. Each season is zipped and downloaded as soon as it's done, so a
# disconnect never costs more than the season in progress. Expect roughly 45 minutes per season.
# The bottom of the output shows a progress bar and an estimate of the total time left for
# all seasons. The estimate starts from rough guesses and sharpens as each kind of step is
# timed. The log scrolls above it; the full log is saved to /content/pitchwx_wxoba_log.txt.
# Output: /content/pitchwx_wxoba_<year>.zip for each year in YEARS
#   statcast_<year>_pa.parquet    every plate-appearance-ending pitch, with hit coordinates
#   game_details_<year>.csv       venue, elevation, roof, MLB temperature and wind, first pitch
#   metars_<year>.csv, venue_stations_<year>.csv   airport weather (Iowa Environmental Mesonet)
#   player_names_<year>.csv       names (Chadwick Bureau register, via pybaseball)
# MLB data is for personal, non-commercial use: keep it private, don't redistribute.
# Starts in 2022, the first season with humidors in every park.

!pip -q install pybaseball pyarrow

import contextlib
import datetime as dt
import html
import io
import math
import os
import time
import warnings
import zipfile
from collections import defaultdict, deque
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from IPython.display import HTML, display
from pybaseball import cache, playerid_reverse_lookup, statcast

warnings.filterwarnings("ignore", category=FutureWarning)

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
OUT = "/content"
TZ = ZoneInfo("America/New_York")  # time zone for the "finishes around" clock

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


# ---------------------------------------------------------------- progress display
# Rough seconds per step, used until the script has timed a few steps of each kind itself.
GUESS = {"week": 40.0, "game": 0.5, "station": 8.0, "names": 20.0, "zip": 5.0}
LABEL = {"week": "Statcast weeks", "game": "game details", "station": "airport weather stations",
         "names": "player names", "zip": "zipping"}


def clock(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


class Progress:
    """Log panel on top; progress bar and total-time-left line underneath it."""

    def __init__(self, years):
        self.t0 = time.time()
        self.lines = deque(maxlen=30)
        self.logfile = open(f"{OUT}/pitchwx_wxoba_log.txt", "a")
        self.total, self.done = {}, defaultdict(int)
        self.spent, self.timed = defaultdict(float), defaultdict(int)
        stations = len({s for pair in VENUES.values() for s in pair})
        for y in years:  # first guesses; replaced with real counts as each stage starts
            start, end = (dt.date.fromisoformat(x) for x in WINDOW[y])
            self.total.update({(y, "week"): math.ceil(((end - start).days + 1) / 7),
                               (y, "game"): 2430, (y, "station"): stations,
                               (y, "names"): 1, (y, "zip"): 1})
        self.stage, self.note, self.drawn = None, "", 0.0
        self.log_view = display(HTML(""), display_id=True)
        self.bar_view = display(HTML(""), display_id=True)

    def log(self, line):
        if line.strip():
            self.lines.append(line)
            self.logfile.write(line + "\n")
            self.logfile.flush()
        self.draw()

    def start(self, year, kind, total=None):
        self.stage = (year, kind)
        if total is not None:
            self.total[(year, kind)] = total
        self.draw(force=True)

    def step(self, year, kind, seconds=None, n=1):
        """Count n finished steps. Pass seconds only for steps that ran (not ones read from cache)."""
        self.done[(year, kind)] += n
        if seconds is not None:
            self.spent[kind] += seconds
            self.timed[kind] += n
        self.draw()

    def skip_season(self, year):
        for (y, kind), n in self.total.items():
            if y == year:
                self.done[(y, kind)] = n

    def per_step(self, kind):
        # the guess counts as 3 timed steps, so one slow step can't swing the estimate
        return (self.spent[kind] + 3 * GUESS[kind]) / (self.timed[kind] + 3)

    def draw(self, force=False):
        now = time.time()
        if not force and now - self.drawn < 1:
            return
        self.drawn = now
        left = sum(max(n - self.done[k], 0) * self.per_step(k[1]) for k, n in self.total.items())
        done = sum(min(self.done[k], n) * self.per_step(k[1]) for k, n in self.total.items())
        frac = done / (done + left) if done + left else 1.0
        if self.note:
            where = self.note
        elif self.stage:
            y, kind = self.stage
            where = f"{y}: {LABEL[kind]} {self.done[self.stage]:,} of {self.total[self.stage]:,}"
        else:
            where = "starting"
        if left < 1:
            eta = "All done"
        else:
            finish = (dt.datetime.now(TZ) + dt.timedelta(seconds=left)).strftime("%-I:%M %p")
            eta = f"About {clock(left)} left (finishes around {finish} ET)"
        log = html.escape("\n".join(self.lines))
        self.log_view.update(HTML(
            f"<pre style='margin:0;font-size:12px;white-space:pre-wrap'>{log}</pre>"))
        self.bar_view.update(HTML(
            "<div style='max-width:640px;font-family:sans-serif;font-size:13px;margin-top:8px'>"
            "<div style='background:#d0d0d0;border-radius:6px;height:14px;overflow:hidden'>"
            f"<div style='background:#1a73e8;height:14px;width:{100 * frac:.1f}%'></div></div>"
            f"<div style='margin-top:4px'>{100 * frac:.0f}% &middot; {html.escape(where)}"
            f" &middot; {clock(now - self.t0)} elapsed</div>"
            f"<div style='margin-top:2px'><b>{eta}</b></div></div>"))


class LogWriter(io.TextIOBase):
    """Sends print() output to the log panel so the progress bar stays at the bottom."""

    def __init__(self, progress):
        self.progress, self.buf = progress, ""

    def write(self, s):
        self.buf += s
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            self.progress.log(line)
        return len(s)


# ---------------------------------------------------------------- data pulls
def pull_statcast(year, out):
    start, end = (dt.date.fromisoformat(x) for x in WINDOW[year])
    os.makedirs(f"{out}/weeks", exist_ok=True)
    P.start(year, "week")
    d = start
    while d <= end:
        e = min(d + dt.timedelta(days=6), end)
        path = f"{out}/weeks/pa_{d:%Y%m%d}.parquet"
        if os.path.exists(path):
            P.step(year, "week")
        else:
            t = time.time()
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
            P.step(year, "week", time.time() - t)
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
    P.start(year, "game", total=len(set(game_pks)))
    P.step(year, "game", n=len(set(game_pks)) - len(todo))
    rows = []
    for i, pk in enumerate(todo, 1):
        t = time.time()
        try:
            feed = requests.get(FEED.format(pk=int(pk)), timeout=60).json()
        except Exception as exc:
            print(f"  {pk}: {exc}")
            P.step(year, "game", time.time() - t)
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
            "mlb_wind": wx.get("wind"),
            "roof_closed": cond.lower() in {"roof closed", "dome"} if cond else None,
            "first_pitch_utc": first_pitch(feed)})
        if i % 100 == 0:  # save progress so a disconnect doesn't lose it
            pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
            print(f"  games {i}/{len(todo)}")
        time.sleep(0.2)
        P.step(year, "game", time.time() - t)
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
    stations = sorted({s for pair in used.values() for s in pair})
    P.start(year, "station", total=len(stations))
    frames = []
    for st in stations:
        path = f"{out}/stations/{st}.csv"
        t, cached = time.time(), os.path.exists(path)
        if not cached:
            fetch_station(st, *WINDOW[year]).to_csv(path, index=False)
            time.sleep(2)  # be polite to the IEM server
        f = pd.read_csv(path)
        print(f"  {st}: {len(f):,} observations")
        if len(f):
            frames.append(f)
        P.step(year, "station", None if cached else time.time() - t)
    pd.concat(frames, ignore_index=True).to_csv(f"{out}/metars_{year}.csv", index=False)
    pd.DataFrame([{"venue_name": v, "station": a, "backup_station": b}
                  for v, (a, b) in used.items()]).to_csv(f"{out}/venue_stations_{year}.csv",
                                                         index=False)


def pull_names(year, out, pa):
    P.start(year, "names")
    t = time.time()
    ids = sorted(set(pa.batter.dropna().astype(int)) | set(pa.pitcher.dropna().astype(int)))
    n = playerid_reverse_lookup(ids, key_type="mlbam").rename(columns={"key_mlbam": "mlbam_id"})
    n["name"] = n.name_last.str.title() + ", " + n.name_first.str.title()
    n[["mlbam_id", "name"]].drop_duplicates("mlbam_id").to_csv(
        f"{out}/player_names_{year}.csv", index=False)
    P.step(year, "names", time.time() - t)


def zip_season(year, out, zpath):
    P.start(year, "zip")
    t = time.time()
    with zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_DEFLATED) as z:
        for name in (f"statcast_{year}_pa.parquet", f"game_details_{year}.csv",
                     f"metars_{year}.csv", f"venue_stations_{year}.csv",
                     f"player_names_{year}.csv"):
            z.write(f"{out}/{name}", name)
    os.replace(zpath + ".part", zpath)  # a half-written zip never looks finished
    P.step(year, "zip", time.time() - t)


def download(zpath):
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("  Download it from the Files panel on the left.")


# ---------------------------------------------------------------- run
P = Progress(YEARS)
with contextlib.redirect_stdout(LogWriter(P)):
    try:
        for year in YEARS:
            out = f"{OUT}/pitchwx_wxoba_{year}"
            zpath = f"{OUT}/pitchwx_wxoba_{year}.zip"
            if os.path.exists(zpath):
                print(f"=== {year}: already done ({zpath}); skipping. "
                      "It's in the Files panel if you need it again.")
                P.skip_season(year)
                continue
            os.makedirs(out, exist_ok=True)
            print(f"=== {year}: Statcast")
            pa = pull_statcast(year, out)
            print(f"=== {year}: {len(pa):,} plate appearances in {pa.game_pk.nunique():,} games;"
                  " game details")
            games = pull_games(year, out, pa.game_pk.unique())
            print(f"=== {year}: {len(games):,} games; airport weather")
            pull_metars(year, out, games)
            print(f"=== {year}: player names")
            pull_names(year, out, pa)
            zip_season(year, out, zpath)
            print(f"=== {year} done: {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB)")
            download(zpath)
        P.note = "Finished: every season is zipped"
    except BaseException as exc:
        P.note = f"Stopped: {type(exc).__name__}. Re-run the cell to pick up where it left off."
        raise
    finally:
        P.draw(force=True)
        P.logfile.close()
