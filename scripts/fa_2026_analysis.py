"""Free-agent pitchers and thin air: the 2026 analysis behind the blog post.

Steps, in order:
  1. League screen: the air density each 2026 pitcher threw in, vs. the league
     average (Figure 1), plus wOBA and expected wOBA.
  2. Free-agent percentiles: each pitch's movement as thrown, in league-average
     air, and (for Rockies pitchers) in their own games away from Coors.
  3. Leavers test: every pitcher who left the Rockies (2025 to 2026, or during
     2026), and the one who joined, compared before vs. after the move. The
     prediction uses density slopes fitted on 2026 pitchers who never pitched
     for Colorado, so the test is independent of the pitchers it checks
     (Figure 2). Whiffs, strikeouts and run value are compared by phase, with
     a bootstrap by game.
  4. Coors vs. away total break for four free agents, with the break the air
     alone predicts (Figure 3).
  5. Average air at each team's home park (Figure 4).

Air density for each game comes from MLB's game-time temperature at the park, the
park's elevation, and (with --metars) the pressure and dew point at the nearest
airport at first pitch. Without METARs, or under a closed roof for moisture, it
falls back to standard pressure (29.92 inHg) and 50% humidity.

Inputs:
  --season  folder from notebooks/colab_fa_2026_pull.py:
              statcast_2026_regular_season.parquet, game_details_2026.csv
  --data    Rockies files used by coors_check.py:
              col_all_2023_2026_pitches.csv, game_details.csv, game_details_item4.csv

Outputs (in --out): pitcher_screen_2026.csv, fig1_league_air.csv,
  candidate_pitches.csv, league2026_density_slopes.csv, leavers_by_pitch.csv,
  fig2_leavers.csv, leavers_outcomes.csv, fig3_total_break.csv, fig4_home_air.csv

Usage:
    python scripts/fa_2026_analysis.py --season pitchwx_fa_2026 --data data_out --out outputs \
        --metars pitchwx_metars
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pitchwx.analysis import EXCLUDED_PITCH_TYPES, clustered_ols
from pitchwx.ingest.gamefeed import roof_closed_flag
from pitchwx.weather.density import density_from_metar
from pitchwx.weather.observations import dewpoint_from_rh

EXCLUDED = EXCLUDED_PITCH_TYPES | {"CS", "KN", "SC"}
COORS = "Coors Field"
# Same-month three-park density slopes from the white paper (movement % per 1% density).
PAPER_SLOPES = {"FF": .94, "SI": .71, "CH": 1.14, "SL": 1.15, "ST": 1.08, "SV": 1.08,
                "FC": 1.01, "CU": 1.42, "KC": 1.42, "FS": 1.0, "FO": 1.0}
FREE_AGENTS = {"Lorenzen, Michael": 547179, "Sugano, Tomoyuki": 608372,
               "Romano, Jordan": 605447, "Quintana, Jose": 500779,
               "Iglesias, Raisel": 628452, "Ray, Robbie": 592662}
FIG3_PITCHERS = ["Lorenzen, Michael", "Sugano, Tomoyuki", "Romano, Jordan", "Quintana, Jose"]
INDOOR_RH = 50         # % relative humidity assumed under a closed roof
MIN_SCREEN = 400       # pitches for the league screen
MIN_MOVE = 30          # pitches of a type before and after (leavers) or at/away from Coors
SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
          "foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
N_BOOT = 1000


def load_metars(folder: Path | None, season: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """METARs and the venue-to-station table from colab_metar_pull.py, if present."""
    if folder is None or not (folder / f"metars_{season}.csv").exists():
        return None
    obs = pd.read_csv(folder / f"metars_{season}.csv", usecols=["station", "valid", "dwpf", "alti"])
    obs["valid"] = pd.to_datetime(obs.valid, utc=True)
    obs = obs.dropna(subset=["dwpf", "alti"]).sort_values("valid")
    stations = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("venue_stations*.csv"))])
    return obs, stations.drop_duplicates("venue_name", keep="last").set_index("venue_name")


def game_air(games: pd.DataFrame, metars: tuple | None = None) -> pd.DataFrame:
    """Air density per game.

    Temperature is MLB's game-time reading at the park. Pressure and dew point come from
    the METAR nearest first pitch (within 90 minutes) at the park's nearest airport, or its
    backup. Under a closed roof or dome the outdoor pressure still applies but outdoor
    moisture doesn't, so those games use 50% relative humidity at the indoor temperature.
    A missing or unknown roof state falls back to outdoor conditions. Games without a
    usable METAR fall back to standard pressure (29.92 inHg) and 50% humidity. The result
    also carries rho_assumed: the fallback method for every game.
    """
    g = games.copy()
    g["temp_f"] = pd.to_numeric(g.mlb_temp_f, errors="coerce")
    g = g[g.venue_elevation_ft.notna() & g.temp_f.notna()].copy()
    temp_c = (g.temp_f - 32) * 5 / 9
    indoor_dew_f = dewpoint_from_rh(temp_c, INDOOR_RH) * 9 / 5 + 32
    g["rho_assumed"] = density_from_metar(g.temp_f, indoor_dew_f, 29.92, g.venue_elevation_ft)
    g["alti"], g["dew_f"], g["air_source"] = 29.92, indoor_dew_f, "assumed"
    if metars is not None:
        obs, stations = metars
        g["t"] = pd.to_datetime(g.first_pitch_utc, utc=True)
        for col in ("station", "backup_station"):
            code = g.venue_name.map(stations[col])
            todo = g.air_source.eq("assumed") & code.notna() & g.t.notna()
            for st in code[todo].unique():
                rows = g.loc[todo & code.eq(st), ["game_pk", "t"]].sort_values("t")
                hit = pd.merge_asof(rows, obs.loc[obs.station == st, ["valid", "dwpf", "alti"]],
                                    left_on="t", right_on="valid", direction="nearest",
                                    tolerance=pd.Timedelta("90min")).dropna(subset=["alti"])
                hit = hit.set_index("game_pk")
                found = g.game_pk.isin(hit.index)
                g.loc[found, "alti"] = g.loc[found, "game_pk"].map(hit.alti)
                g.loc[found, "metar_dew_f"] = g.loc[found, "game_pk"].map(hit.dwpf)
                g.loc[found, "air_source"] = f"metar:{col}"
        closed = roof_closed_flag(g.roof_closed)
        outdoor = g.air_source.str.startswith("metar") & ~closed
        # dew point can't exceed the air temperature at the park
        g.loc[outdoor, "dew_f"] = np.minimum(g.loc[outdoor, "metar_dew_f"],
                                             g.loc[outdoor, "temp_f"])
    g["rho"] = density_from_metar(g.temp_f, g.dew_f, g.alti, g.venue_elevation_ft)
    return g[["game_pk", "venue_name", "rho", "rho_assumed", "air_source", "temp_f", "dew_f",
              "alti"]]


def prepare(pitches: pd.DataFrame, games: pd.DataFrame, metars: tuple | None) -> pd.DataFrame:
    p = pitches.merge(game_air(games, metars), on="game_pk")
    p = p[~p.pitch_type.isin(EXCLUDED) & (p.release_speed >= 60)]
    p = p.dropna(subset=["pfx_x", "pfx_z"]).copy()
    p["move"] = np.hypot(p.pfx_x, p.pfx_z) * 12              # total break, inches
    top = p.inning_topbot.str.lower().eq("top")
    p["team"] = np.where(top, p.home_team, p.away_team)      # pitcher's team
    p["date"] = pd.to_datetime(p.game_date)
    return p


def load(season: Path, data: Path, metar_dir: Path | None
         ) -> tuple[pd.DataFrame, pd.DataFrame, float, str]:
    """Pitches with air. Also returns the air column the leavers test should use.

    The leavers test compares 2025 with 2026, so both seasons must be measured the same way:
    it uses METAR air only when METARs exist for both seasons.
    """
    m26, m25 = load_metars(metar_dir, 2026), load_metars(metar_dir, 2025)
    p26 = prepare(pd.read_parquet(season / "statcast_2026_regular_season.parquet"),
                  pd.read_csv(season / "game_details_2026.csv"), m26)
    c = pd.read_csv(data / "col_all_2023_2026_pitches.csv")
    c = c[pd.to_datetime(c.game_date).dt.year == 2025]
    old = pd.concat([pd.read_csv(data / f) for f in ["game_details.csv", "game_details_item4.csv"]])
    c25 = prepare(c, old.drop_duplicates("game_pk"), m25)
    leaver_air = "rho" if (m26 is None) == (m25 is None) else "rho_assumed"
    for name, d in (("2026", p26), ("2025 Rockies games", c25)):
        src = d.drop_duplicates("game_pk").air_source.value_counts().to_dict()
        print(f"air source by game, {name}: {src}")
    print(f"leavers test uses: {leaver_air}")
    ref = p26.rho.mean()                                     # league pitch-weighted air, 2026
    for d in (p26, c25):
        d["dpct"] = (d.rho / ref - 1) * 100
    p26["s"] = p26.pitch_type.map(PAPER_SLOPES).fillna(1.0)
    # movement restated to league-average air: neutral = observed / (1 + s * d / 100)
    p26["neutral"] = p26.move / (1 + p26.s * p26.dpct / 100)
    return p26, c25, ref, leaver_air


# --- 1. league screen ---------------------------------------------------------------------------

def plate_appearances(p: pd.DataFrame) -> pd.DataFrame:
    pa = p[p.woba_denom == 1].copy()
    pa["xw"] = np.where(pa.estimated_woba_using_speedangle.notna(),
                        pa.estimated_woba_using_speedangle, pa.woba_value)
    return pa


def screen(p: pd.DataFrame) -> pd.DataFrame:
    pa = plate_appearances(p)
    rows = []
    for pid, d in p.groupby("pitcher"):
        if len(d) < MIN_SCREEN:
            continue
        q = pa[pa.pitcher == pid]
        hidden = d.neutral - d.move
        rows.append(dict(pitcher=pid, name=d.player_name.iloc[0],
                         team="/".join(d.team.value_counts().index[:2]),
                         pitched_for_col=bool((d.team == "COL").any()), pitches=len(d),
                         coors_share=(d.venue_name == COORS).mean(),
                         air_vs_league=d.dpct.mean(), hidden_pct=hidden.sum() / d.move.sum() * 100,
                         woba=q.woba_value.mean(), xwoba=q.xw.mean(), pa=len(q)))
    return pd.DataFrame(rows)


def report_screen(s: pd.DataFrame) -> None:
    thin = s[s.air_vs_league < -4]
    never = s[s.coors_share == 0]
    print(f"{len(s)} pitchers with {MIN_SCREEN}+ pitches; "
          f"{(s.air_vs_league.abs() <= 3).mean():.1%} within 3% of league air")
    print(f"{len(thin)} more than 4% thinner; Rockies among them: {thin.pitched_for_col.sum()}")
    print(thin[["name", "team", "air_vs_league", "coors_share"]].round(2).to_string(index=False))
    print(f"never pitched at Coors: {never.air_vs_league.min():+.1f}% to "
          f"{never.air_vs_league.max():+.1f}%; Rockies pitchers in screen: "
          f"{s.pitched_for_col.sum()}")


# --- 2. free-agent percentiles ------------------------------------------------------------------

def candidate_pitches(p: pd.DataFrame) -> pd.DataFrame:
    """Percentile of each pitch's movement among 2026 pitchers.

    The reference group is every other pitcher with 100+ of that pitch type away from Coors.
    The pitcher himself is left out: his own road average would otherwise sit in the
    group as an exact tie, and floating-point noise would decide which side of it he lands.
    """
    away_all = p[p.venue_name != COORS]
    lg = away_all.groupby(["pitcher", "pitch_type"]).agg(n=("neutral", "size"),
                                                         neutral=("neutral", "mean"))
    lg = lg[lg.n >= 100].reset_index()

    def pctl(pt: str, v: float, pid: int) -> float:
        ref = lg[(lg.pitch_type == pt) & (lg.pitcher != pid)].neutral
        return stats.percentileofscore(ref, v) if len(ref) > 20 and v == v else float("nan")

    rows = []
    for name, pid in FREE_AGENTS.items():
        d = p[p.pitcher == pid]
        for pt, s in d.groupby("pitch_type"):
            if len(s) < 60:
                continue
            away = s[s.venue_name != COORS]
            road = away.neutral.mean() if len(away) >= 40 else float("nan")
            rows.append(dict(pitcher=name, pitch=pt, n=len(s), usage=len(s) / len(d),
                             move_obs=s.move.mean(), move_neutral=s.neutral.mean(),
                             move_noncoors_neutral=road, pctl_obs=pctl(pt, s.move.mean(), pid),
                             pctl_neutral=pctl(pt, s.neutral.mean(), pid),
                             pctl_noncoors=pctl(pt, road, pid)))
    return pd.DataFrame(rows).sort_values(["pitcher", "usage"], ascending=[True, False])


def report_free_agents(p: pd.DataFrame) -> None:
    pa = plate_appearances(p)
    for name, pid in FREE_AGENTS.items():
        d, q = p[p.pitcher == pid], pa[pa.pitcher == pid]
        co, qc = d.venue_name.eq(COORS), q.venue_name.eq(COORS)
        print(f"\n{name}: {len(d)} pitches, air {d.dpct.mean():+.1f}%, "
              f"Coors share {co.mean():.0%}, wOBA {q.woba_value.mean():.3f} "
              f"vs xwOBA {q.xw.mean():.3f} ({len(q)} PA)")
        if co.any() and (~co).any():
            print(f"  Coors wOBA {q[qc].woba_value.mean():.3f} ({qc.sum()} PA), elsewhere "
                  f"{q[~qc].woba_value.mean():.3f} (x {q[~qc].xw.mean():.3f}, {(~qc).sum()} PA)")
            split = d.groupby([co.rename("coors"), "pitch_type"]).move.mean().unstack(0)
            split = split[d.pitch_type.value_counts().reindex(split.index) >= 40]
            print("  Coors vs elsewhere, % change in break:",
                  ((split[True] / split[False] - 1) * 100).round(1).to_dict())


# --- 3. leavers test ----------------------------------------------------------------------------

def find_moves(p26: pd.DataFrame, c25: pd.DataFrame) -> list[tuple]:
    moves = []
    for pid, d in p26.groupby("pitcher"):                   # midseason 2026
        first = d.groupby("team").date.min().sort_values()
        if "COL" not in first.index or len(first) < 2:
            continue
        for t in first.index:
            if t == "COL":
                continue
            col_first = first["COL"] < first[t]
            col, other = d[d.team == "COL"], d[d.team == t]
            before, after = (col, other) if col_first else (other, col)
            moves.append(("2026 midseason", "left COL" if col_first else "joined COL", pid,
                          d.player_name.iloc[0], before, after))
    for pid, b in c25[c25.team == "COL"].groupby("pitcher"):  # offseason, no COL pitches in 2026
        a = p26[p26.pitcher == pid]
        if a.empty or (a.team == "COL").any():
            continue
        moves.append(("2025 to 2026", "left COL", pid, b.player_name.iloc[0], b, a))
    return moves


def predicted_change(slope: float, rho_before: float, rho_after: float, ref: float) -> float:
    """% movement change the air predicts when density goes from before to after."""
    db, da = rho_before / ref - 1, rho_after / ref - 1
    return ((1 + slope * da) / (1 + slope * db) - 1) * 100


def league_slopes(p26: pd.DataFrame, c25: pd.DataFrame, air: str = "rho") -> dict[str, dict]:
    """Within-month density, spin and velocity coefficients by pitch type.

    Every pitcher who pitched for Colorado in 2025 or 2026 is left out.
    """
    col_ids = set(c25[c25.team == "COL"].pitcher) | set(p26[p26.team == "COL"].pitcher)
    lg = p26[~p26.pitcher.isin(col_ids)].copy()
    lg["month"] = lg.date.dt.month
    key = ["pitcher", "pitch_type", "month"]
    lg = lg[lg.groupby(key).move.transform("size") >= 20].copy()
    g = lg.groupby(key)
    lg["move_pct"] = (lg.move / g.move.transform("mean") - 1) * 100
    lg["density_pct"] = (lg[air] / g[air].transform("mean") - 1) * 100
    lg["spin_dev"] = (lg.release_spin_rate - g.release_spin_rate.transform("mean")) / 100
    lg["velo_dev"] = lg.release_speed - g.release_speed.transform("mean")
    coef = {}
    for pt, d in lg.groupby("pitch_type"):
        if len(d) < 5000:
            continue
        fit = clustered_ols(d.dropna(subset=["spin_dev", "velo_dev"]),
                            ["density_pct", "spin_dev", "velo_dev"])
        coef[pt] = fit["coef"]
        print(f"{pt}: density slope {fit['coef']['density_pct']:.2f} "
              f"(SE {fit['se']['density_pct']:.2f}), n {len(d)}")
    return coef


def leaver_rows(moves: list[tuple], ref: float, coef: dict[str, dict],
                air: str = "rho") -> pd.DataFrame:
    rows = []
    for when, direction, pid, name, b, a in moves:
        for pt in sorted(set(b.pitch_type.dropna()) & set(a.pitch_type.dropna())):
            bb, aa = b[b.pitch_type == pt], a[a.pitch_type == pt]
            if len(bb) < MIN_MOVE or len(aa) < MIN_MOVE:
                continue
            road = bb[bb.venue_name != COORS]
            spin_change = aa.release_spin_rate.mean() - bb.release_spin_rate.mean()
            velo_change = aa.release_speed.mean() - bb.release_speed.mean()
            actual = (aa.move.mean() / bb.move.mean() - 1) * 100
            c = coef.get(pt)
            part = c["spin_dev"] * spin_change / 100 + c["velo_dev"] * velo_change if c else 0.0
            slope26 = c["density_pct"] if c else 1.1
            rb, ra = bb[air].mean(), aa[air].mean()
            rows.append(dict(
                when=when, direction=direction, pitcher=name, pid=pid, pitch=pt,
                n_before=len(bb), n_after=len(aa),
                new_team=a.team.mode().iloc[0] if direction == "left COL" else "COL",
                air_change=(ra / rb - 1) * 100,
                predicted=predicted_change(PAPER_SLOPES.get(pt, 1.0), rb, ra, ref),
                predicted_league26=predicted_change(slope26, rb, ra, ref),
                actual=actual, spin_velo_part=part, actual_adj=actual - part,
                spin_change=spin_change, velo_change=velo_change,
                se=np.hypot(aa.move.std() / np.sqrt(len(aa)) / aa.move.mean(),
                            bb.move.std() / np.sqrt(len(bb)) / bb.move.mean()) * 100,
                move_before=bb.move.mean(), move_after=aa.move.mean(),
                road_move_before=road.move.mean() if len(road) >= 20 else np.nan))
    return pd.DataFrame(rows)


def per_pitcher(r: pd.DataFrame) -> pd.DataFrame:
    """Pitch-weighted prediction and spin/velo-adjusted change per pitcher (Figure 2)."""
    out = []
    for (name, direction, team), d in r.groupby(["pitcher", "direction", "new_team"]):
        w = d.n_before + d.n_after
        se = np.sqrt(np.sum((w * d.se) ** 2)) / w.sum()
        act = np.average(d.actual_adj, weights=w)
        out.append(dict(pitcher=name, direction=direction, new_team=team, when=d.when.iloc[0],
                        pred=np.average(d.predicted_league26, weights=w), act=act,
                        raw=np.average(d.actual, weights=w), lo=act - 1.96 * se,
                        hi=act + 1.96 * se, pitches=int(w.sum())))
    return pd.DataFrame(out).sort_values("act")


def report_leavers(r: pd.DataFrame, fig2: pd.DataFrame) -> None:
    lv = fig2[fig2.direction == "left COL"]
    up = int((lv.raw > 0).sum())
    print(f"\nleavers: {len(lv)}; mean predicted {lv.pred.mean():.1f}%, actual (spin/velo "
          f"adjusted) {lv.act.mean():.1f}%; {up}/{len(lv)} rose, binomial p = "
          f"{stats.binomtest(up, len(lv)).pvalue:.4f}")
    rr = r[(r.direction == "left COL") & r.road_move_before.notna()]
    x = (rr.move_after / rr.road_move_before - 1) * 100
    print(f"after vs Rockies-road break: weighted mean {np.average(x, weights=rr.n_after):+.1f}% "
          f"({len(rr)} pitcher-pitch pairs)")
    print(r[r.direction == "joined COL"][["pitcher", "pitch", "predicted_league26", "actual",
                                          "actual_adj"]].round(1).to_string(index=False))


def outcome_rates(o: pd.DataFrame) -> pd.Series:
    swings = o.description.isin(SWINGS).sum()
    pa = (o.events.notna() & (o.events != "")).sum()
    return pd.Series(dict(pitches=len(o),
                          whiff_per_swing=o.description.isin(WHIFFS).sum() / swings * 100,
                          k_pct=o.events.fillna("").str.contains("strikeout").sum() / pa * 100,
                          runs_per_100=-o.delta_run_exp.mean() * 100))


def outcomes(moves: list[tuple], tested: set[int], seed: int = 3) -> pd.DataFrame:
    """Leavers' whiffs, strikeouts and run value at Coors, on the Rockies road, and after.

    Only the leavers in the movement test (``tested``) are included.
    """
    parts = []
    for _, direction, pid, name, b, a in moves:
        if direction != "left COL" or pid not in tested:
            continue
        for phase, d in [("Coors", b[b.venue_name == COORS]),
                         ("Rockies road", b[b.venue_name != COORS]), ("New team", a)]:
            parts.append(d[["description", "events", "delta_run_exp", "game_pk"]]
                         .assign(pitcher_name=name, phase=phase))
    o = pd.concat(parts)
    summary = pd.DataFrame({ph: outcome_rates(o[o.phase == ph])
                            for ph in ["Coors", "Rockies road", "New team"]}).T
    print("\n", summary.round(2))
    rng = np.random.default_rng(seed)
    by = {ph: dict(tuple(o[o.phase == ph].groupby("game_pk"))) for ph in ["Coors", "New team"]}
    diffs = []
    for _ in range(N_BOOT):
        res = {}
        for ph, games in by.items():
            keys = list(games)
            pick = rng.choice(len(keys), len(keys))
            res[ph] = outcome_rates(pd.concat([games[keys[i]] for i in pick]))
        diffs.append(res["New team"] - res["Coors"])
    diffs = pd.DataFrame(diffs)
    for col in ["whiff_per_swing", "k_pct", "runs_per_100"]:
        lo, hi = np.percentile(diffs[col], [2.5, 97.5])
        point = summary.loc["New team", col] - summary.loc["Coors", col]
        print(f"new team - Coors, {col}: {point:+.1f} "
              f"(95% bootstrap interval {lo:+.1f} to {hi:+.1f})")
    return summary


# --- 5. home-park air by team -------------------------------------------------------------------

def home_park_air(season: Path, ref: float, metars: tuple | None = None) -> pd.DataFrame:
    """Average air density at each team's main home park in 2026, % vs. the league average."""
    games = pd.read_csv(season / "game_details_2026.csv")
    home = pd.read_parquet(season / "statcast_2026_regular_season.parquet",
                           columns=["game_pk", "home_team"]).drop_duplicates("game_pk")
    a = game_air(games, metars).merge(home, on="game_pk")
    a = a.merge(games[["game_pk", "roof_type", "roof_closed"]], on="game_pk")
    a["air"] = (a.rho / ref - 1) * 100
    counts = a.groupby(["home_team", "venue_name"]).size().rename("games").reset_index()
    main = counts.sort_values("games").drop_duplicates("home_team", keep="last")
    a = a.merge(main[["home_team", "venue_name"]], on=["home_team", "venue_name"])
    out = a.groupby(["home_team", "venue_name"]).agg(
        games=("air", "size"), air=("air", "mean"), sd=("air", "std"),
        roof_type=("roof_type", "first"), roof_closed_share=("roof_closed", "mean"))
    return out.reset_index().sort_values("air", ascending=False)


# --- 4. Coors vs away for four free agents ------------------------------------------------------

def coors_break(p: pd.DataFrame, coef: dict[str, dict]) -> pd.DataFrame:
    """Total break away from Coors vs. at Coors, and the Coors break the air predicts.

    Predicted = away break x (1 + s*dC/100) / (1 + s*dA/100), with dA and dC the average air
    (% vs league) of the away and Coors pitches and s the league-2026 slope for the pitch type.
    Slurves (SV) take the sweeper (ST) slope.
    """
    slope = {pt: c["density_pct"] for pt, c in coef.items()}
    slope["SV"] = slope["ST"]
    rows = []
    for name in FIG3_PITCHERS:
        d = p[p.pitcher == FREE_AGENTS[name]]
        for pt, g in d.groupby("pitch_type"):
            co = g.venue_name.eq(COORS)
            a, c = g[~co], g[co]
            if len(a) < MIN_MOVE or len(c) < MIN_MOVE:
                continue
            s = slope[pt]
            pred = a.move.mean() * (1 + s * c.dpct.mean() / 100) / (1 + s * a.dpct.mean() / 100)
            rows.append(dict(pitcher=name, pitch=pt, n_away=len(a), n_coors=len(c),
                             away=a.move.mean(), coors=c.move.mean(), pred=pred,
                             air_gap=c.dpct.mean() - a.dpct.mean()))
    out = pd.DataFrame(rows)
    out["obs_pct"] = (out.coors / out.away - 1) * 100
    out["pred_pct"] = (out.pred / out.away - 1) * 100
    print(f"\nFigure 3: {(out.coors < out.away).sum()} of {len(out)} pitch types broke less at "
          f"Coors; mean change {(out.coors - out.away).mean():+.1f} in. vs "
          f"{(out.pred - out.away).mean():+.1f} predicted; air {out.air_gap.mean():.1f}%")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=Path, default=Path("pitchwx_fa_2026"))
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--metars", type=Path, default=None,
                    help="folder from colab_metar_pull.py (metars_<season>.csv)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    p26, c25, ref, leaver_air = load(args.season, args.data, args.metars)
    print(f"{len(p26):,} pitches with air; league reference density {ref:.4f} kg/m3")

    s = screen(p26)
    s.to_csv(args.out / "pitcher_screen_2026.csv", index=False)
    report_screen(s)
    s.assign(free_agent=s.pitcher.isin(FREE_AGENTS.values()))[
        ["pitcher", "name", "pitched_for_col", "air_vs_league", "free_agent"]
    ].round(1).to_csv(args.out / "fig1_league_air.csv", index=False)

    candidate_pitches(p26).round(2).to_csv(args.out / "candidate_pitches.csv", index=False)
    report_free_agents(p26)

    coef = league_slopes(p26, c25)
    pd.Series({pt: c["density_pct"] for pt, c in coef.items()}).to_csv(
        args.out / "league2026_density_slopes.csv", header=["slope"])
    if leaver_air == "rho":
        coef_lv, ref_lv = coef, ref
    else:
        coef_lv, ref_lv = league_slopes(p26, c25, air=leaver_air), p26[leaver_air].mean()
    moves = find_moves(p26, c25)
    r = leaver_rows(moves, ref_lv, coef_lv, air=leaver_air)
    r.to_csv(args.out / "leavers_by_pitch.csv", index=False)
    fig2 = per_pitcher(r)
    fig2.round(1).to_csv(args.out / "fig2_leavers.csv", index=False)
    report_leavers(r, fig2)
    tested = set(r[r.direction == "left COL"].pid)
    outcomes(moves, tested).to_csv(args.out / "leavers_outcomes.csv")

    coors_break(p26, coef).round(1).to_csv(args.out / "fig3_total_break.csv", index=False)
    home = home_park_air(args.season, ref, load_metars(args.metars, 2026))
    home.round(2).to_csv(args.out / "fig4_home_air.csv", index=False)
    print("\nHome-park air, % vs. league:")
    print(home[["home_team", "air"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
