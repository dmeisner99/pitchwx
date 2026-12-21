"""Does air density change pitch outcomes through movement, beyond batted-ball carry?

wxOBA showed that air density's effect on batted balls hits nearly every pitcher alike, so
it barely changes which pitcher to use. If weather-aware pitching decisions are worth
anything, the value has to come through pitch movement: whiffs, chases, called strikes and
walks. This script tests that channel, within pitcher and pitch type.

Two checks separate the air itself from the cold that usually comes with dense air:
  1. Each game's air density (relative to its park state's average) is split into the part
     driven by temperature and the part driven by pressure and humidity. Magnus force
     depends only on density, so a movement effect should show up equally per 1% in both.
     Grip, velocity and hitters' bodies respond to temperature, not pressure.
  2. If the effect runs through movement, pitch types whose movement is more sensitive to
     air (curveballs, changeups) should show larger whiff effects than less sensitive ones.

Models are linear, within pitcher x pitch type x season (fixed effects absorbed by
demeaning), with batter side and, when available, the ball-strike count as controls.
Standard errors are clustered by game. All effects are per 1% denser air.

Inputs (--data folders, for each year in --years): statcast_<year>_pitches.parquet (every
pitch; notebooks/colab_pitches_pull.py) or statcast_<year>_regular_season.parquet,
game_details_<year>.csv, and metars_<year>.csv + venue_stations*.csv (here or --metars).
Outputs (in --out): movement_channel.txt, movement_channel_by_type.csv

Usage:
    python scripts/movement_channel.py --years 2026 --data pitchwx_fa_2026 \
        --metars pitchwx_metars --out outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fa_2026_analysis import game_air, load_metars  # noqa: E402

from pitchwx.ingest.gamefeed import roof_closed_flag  # noqa: E402
from pitchwx.weather.density import density_from_metar  # noqa: E402

SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
          "foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
CALLED = {"called_strike"}
BALLS = {"ball", "blocked_ball", "pitchout", "hit_by_pitch"}
GROUP = {"FF": "Four-seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider", "ST": "Sweeper",
         "SV": "Sweeper", "CU": "Curveball", "KC": "Curveball", "CS": "Curveball",
         "CH": "Changeup", "FS": "Splitter", "FO": "Splitter"}
MIN_GAMES = 20
# Only the columns used below (keeps five seasons of every pitch within a few GB of memory).
NEEDED = ["game_pk", "game_type", "pitch_type", "description", "events", "zone", "pfx_x", "pfx_z",
          "stand", "p_throws", "pitcher", "balls", "strikes", "release_speed", "release_spin_rate"]


def find(folders: list[Path], name: str) -> Path | None:
    return next((f / name for f in folders if (f / name).exists()), None)


def load(years: list[int], folders: list[Path], metar_dir: Path | None) -> pd.DataFrame:
    files = {}
    games = []
    for y in years:
        sc = (find(folders, f"statcast_{y}_pitches.parquet")
              or find(folders, f"statcast_{y}_regular_season.parquet"))
        gd = find(folders, f"game_details_{y}.csv")
        if sc is None or gd is None:
            raise SystemExit(f"missing pitch data or game_details_{y}.csv")
        gm = pd.read_csv(gd)
        mf = find(([metar_dir] if metar_dir else []) + list(folders), f"metars_{y}.csv")
        air = game_air(gm, load_metars(mf.parent, y) if mf else None)
        g = gm[["game_pk", "venue_id", "venue_elevation_ft", "roof_closed"]].merge(
            air[["game_pk", "rho", "temp_f", "dew_f", "alti", "air_source"]], on="game_pk")
        g = g[g.venue_id.notna()]
        g = g[g.groupby("venue_id").game_pk.transform("size") >= MIN_GAMES].copy()
        g["season"] = y
        games.append(g)
        files[y] = sc
    g = pd.concat(games, ignore_index=True)
    g["closed"] = roof_closed_flag(g.roof_closed)  # unknown falls back to outdoor
    g["state"] = g.venue_id.astype(int).astype(str) + np.where(g.closed, "c", "o")
    # Split each game's density into a temperature part and a pressure + humidity part.
    ref = g.groupby("state")[["temp_f", "dew_f", "alti"]].transform("mean")
    dew_ref = np.minimum(ref.dew_f, g.temp_f)
    rho_t = density_from_metar(g.temp_f, dew_ref, ref.alti, g.venue_elevation_ft)
    rho_ref = density_from_metar(ref.temp_f, ref.dew_f, ref.alti, g.venue_elevation_ft)
    g["dair"] = (g.rho / g.groupby("state").rho.transform("mean") - 1) * 100
    g["d_temp"] = (rho_t / rho_ref - 1) * 100
    g["d_temp"] -= g.groupby("state").d_temp.transform("mean")
    g["d_press"] = g.dair - g.d_temp
    # ... and that second part into pressure alone and humidity alone
    rho_a = density_from_metar(ref.temp_f, np.minimum(ref.dew_f, ref.temp_f), g.alti,
                               g.venue_elevation_ft)
    g["d_alti"] = (rho_a / rho_ref - 1) * 100
    g["d_alti"] -= g.groupby("state").d_alti.transform("mean")
    g["d_humid"] = g.d_press - g.d_alti
    keep = g[["game_pk", "season", "state", "closed", "dair", "d_temp", "d_press", "d_alti",
              "d_humid", "temp_f"]]
    frames = []
    for y in years:  # one season at a time, joined to its games before stacking, to save memory
        have = set(pq.read_schema(files[y]).names)
        p = pd.read_parquet(files[y], columns=[c for c in NEEDED if c in have])
        if "game_type" in p:
            p = p[p.game_type.eq("R")].drop(columns="game_type")
        frames.append(p[p.pitch_type.isin(GROUP)].merge(keep, on="game_pk"))
        del p
    p = pd.concat(frames, ignore_index=True)
    del frames
    p["ptype"] = p.pitch_type.map(GROUP)
    d = p.description
    p["swing"] = d.isin(SWINGS).astype(float)
    p["whiff"] = d.isin(WHIFFS).astype(float)
    p["taken"] = 1 - p.swing
    p["called"] = d.isin(CALLED).astype(float)
    p["ball"] = d.isin(BALLS).astype(float)
    p["in_zone"] = p.zone.between(1, 9).astype(float)
    p["move"] = np.hypot(p.pfx_x.astype(float), p.pfx_z.astype(float)) * 12
    p["same_side"] = p.stand.eq(p.p_throws).astype(float)
    p["fe"] = p.groupby(["pitcher", "pitch_type", "season"], sort=False).ngroup()
    return p


def within(df: pd.DataFrame, cols: list[str], fe: str) -> pd.DataFrame:
    return df[cols] - df.groupby(fe)[cols].transform("mean")


def fit(df: pd.DataFrame, y: str, xs: list[str], controls: list[str], fe: str = "fe"
        ) -> pd.DataFrame:
    """Within-FE OLS of y on xs + controls; game-clustered SEs for xs."""
    cols = [y] + xs + controls
    d = df[cols + [fe, "game_pk"]].dropna(subset=cols)  # copy only what the fit uses
    w = within(d, cols, fe)
    X = w[xs + controls].to_numpy(float)
    Y = w[y].to_numpy(float)
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    e = Y - X @ beta
    s = pd.DataFrame(X * e[:, None]).groupby(d.game_pk.to_numpy()).sum().to_numpy()
    V = xtx_inv @ (s.T @ s) @ xtx_inv
    se = np.sqrt(np.diag(V))
    return pd.DataFrame({"term": xs, "coef": beta[:len(xs)], "se": se[:len(xs)],
                         "n": len(d), "mean_y": d[y].mean()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2026])
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--metars", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    p = load(a.years, a.data, a.metars)
    controls = ["same_side"]
    if {"balls", "strikes"} <= set(p.columns) and p.balls.notna().all():
        cnt = pd.get_dummies(p.balls.astype(int).astype(str) + "-" + p.strikes.astype(int)
                             .astype(str), prefix="c", drop_first=True, dtype=float)
        p = pd.concat([p, cnt], axis=1)
        controls += list(cnt.columns)
    g = p.drop_duplicates("game_pk")
    lines = [f"Seasons {a.years}: {len(p):,} pitches, {p.game_pk.nunique():,} games, "
             f"{p.pitcher.nunique():,} pitchers; controls: batter side"
             + (", count" if len(controls) > 1 else ""),
             f"Game air vs. park-state average: SD {g.dair.std():.2f}% (temperature part "
             f"{g.d_temp.std():.2f}%, pressure + humidity part {g.d_press.std():.2f}% "
             f"[pressure {g.d_alti.std():.2f}%, humidity {g.d_humid.std():.2f}%]; "
             f"correlation {np.corrcoef(g.d_temp, g.d_press)[0, 1]:+.2f})", ""]

    p["log_move"] = np.log(p.move.where(p.move > 1).astype(float))
    air = ["dair", "d_temp", "d_press", "d_alti", "d_humid"]
    pa = p.loc[p.events.notna() & p.events.ne("intent_walk"),
               ["game_pk", "pitcher", "season", "events", "same_side"] + air].copy()
    pa["K"] = pa.events.isin({"strikeout", "strikeout_double_play"}).astype(float)
    pa["BB"] = pa.events.isin({"walk", "hit_by_pitch"}).astype(float)
    pa["fe_pa"] = pa.groupby(["pitcher", "season"], sort=False).ngroup()
    # keep only what the fits below use, so the subsets stay small
    p = p[["game_pk", "fe", "ptype", "same_side", "swing", "whiff", "taken", "called", "in_zone",
           "log_move", "release_speed", "release_spin_rate"] + air + controls[1:]]
    swings = p[p.swing.eq(1)]
    outside = p[p.in_zone.eq(0)]
    takes = p[p.taken.eq(1)]
    specs = [("Movement (% change)", p, "log_move", 100),
             ("Velocity (mph)", p, "release_speed", 1),
             ("Spin rate (rpm)", p, "release_spin_rate", 1),
             ("Whiffs per swing (points)", swings, "whiff", 100),
             ("Chase rate, pitches outside the zone (points)", outside, "swing", 100),
             ("Zone rate (points)", p, "in_zone", 100),
             ("Called strikes per take (points)", takes, "called", 100),
             ("Strikeouts per PA (points; pitcher x season)", pa, "K", 100),
             ("Walks + HBP per PA (points; pitcher x season)", pa, "BB", 100)]
    lines.append("Per 1% denser air, within pitcher x pitch type x season:")
    lines.append(f"{'outcome':48s} {'all air':>16s} {'temperature part':>18s} "
                 f"{'pressure part':>16s}")
    rows = []
    for label, df, y, k in specs:
        fe, ctl = ("fe_pa", ["same_side"]) if y in ("K", "BB") else ("fe", controls)
        one = fit(df, y, ["dair"], ctl, fe).iloc[0]
        two = fit(df, y, ["d_temp", "d_press"], ctl, fe).set_index("term")
        def fmt(c, s, k=k):
            return f"{c * k:+.3f} ({s * k:.3f})"
        lines.append(f"{label:48s} {fmt(one.coef, one.se):>16s} "
                     f"{fmt(two.coef['d_temp'], two.se['d_temp']):>18s} "
                     f"{fmt(two.coef['d_press'], two.se['d_press']):>16s}")
        rows.append({"outcome": label, "coef": one.coef * k, "se": one.se * k,
                     "temp": two.coef["d_temp"] * k, "temp_se": two.se["d_temp"] * k,
                     "press": two.coef["d_press"] * k, "press_se": two.se["d_press"] * k,
                     "n": int(one.n), "mean": one.mean_y * (k if k == 100 else 1)})
    lines.append("(standard errors in parentheses, clustered by game)")
    lines += ["", "Pressure + humidity part split further (outdoor and roofed games):",
              f"{'outcome':48s} {'pressure alone':>16s} {'humidity alone':>16s}"]
    for label, df, y, k in [specs[0], specs[3], specs[-2], specs[-1]]:
        fe, ctl = ("fe_pa", ["same_side"]) if y in ("K", "BB") else ("fe", controls)
        t3 = fit(df, y, ["d_temp", "d_alti", "d_humid"], ctl, fe).set_index("term")
        lines.append(f"{label:48s} {t3.coef['d_alti'] * k:+.3f} ({t3.se['d_alti'] * k:.3f})"
                     f"   {t3.coef['d_humid'] * k:+.3f} ({t3.se['d_humid'] * k:.3f})")

    # pitch-type signature: does the whiff effect follow the movement effect?
    by = []
    for t, x in p.groupby("ptype"):
        mv = fit(x, "log_move", ["dair"], controls).iloc[0]
        wh = fit(x[x.swing.eq(1)], "whiff", ["dair"], controls).iloc[0]
        by.append({"pitch_type": t, "pitches": len(x), "move_pct": mv.coef * 100,
                   "move_se": mv.se * 100, "whiff_pts": wh.coef * 100, "whiff_se": wh.se * 100,
                   "whiff_rate": wh.mean_y * 100})
    by = pd.DataFrame(by).sort_values("move_pct", ascending=False)
    wts = 1 / by.whiff_se ** 2
    slope = np.sum(wts * (by.move_pct - np.average(by.move_pct, weights=wts))
                   * (by.whiff_pts - np.average(by.whiff_pts, weights=wts))) / np.sum(
        wts * (by.move_pct - np.average(by.move_pct, weights=wts)) ** 2)
    lines += ["", "By pitch type, per 1% denser air:", by.round(3).to_string(index=False),
              f"Weighted slope of whiff effect on movement effect: {slope:+.3f} whiff points "
              "per 1% of extra movement sensitivity",
              "Correlation across pitch types: "
              f"{np.corrcoef(by.move_pct, by.whiff_pts)[0, 1]:+.2f}"]
    pd.DataFrame(rows).to_csv(a.out / "movement_channel.csv", index=False)
    by.to_csv(a.out / "movement_channel_by_type.csv", index=False)
    text = "\n".join(lines)
    (a.out / "movement_channel.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
