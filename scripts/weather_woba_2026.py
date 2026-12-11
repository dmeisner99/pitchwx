"""wxOBA (weather-adjusted wOBA), 2026 prototype.

Idea: score every batted ball twice, once in the weather it was actually hit in and once
in its park's typical weather, and credit the difference to the weather. A hitter's (or
pitcher's) wxOBA is his actual wOBA minus that credit, spread over his plate appearances.
Strikeouts, walks and hit-by-pitches are left alone in this version.

    wxOBA = (sum of wOBA values - sum of weather credits) / PA
    weather credit of a ball = f(ball, actual weather) - f(ball, park's typical weather),
        centered so each park's credits sum to zero
    f = the model's expected wOBA value for a ball hit that hard, at that angle, in that
        direction, in that park, in that weather

"Typical weather" means the park's own season-average air and wind, so this removes
day-to-day weather only. The park's altitude and usual climate stay in, because park
factors already handle those; removing them here too would count them twice.

Model: gradient-boosted fractional logit of each batted ball's wOBA value (as a share of
a home run's value, so predictions stay between 0 and 2.0) on exit velocity,
launch angle, batter side, park, air density relative to the park's average, and MLB's
reported wind at the park. With --hits (hit coordinates from
notebooks/colab_hit_locations_2026.py) the model also gets the spray angle, and the wind
is measured along each ball's own path: the tailwind and crosswind that ball flew through.
Without --hits the wind is split into out/in and across the field. Air density is
constrained so denser air can only lower a ball's value, and a tailwind (or wind blowing
out) can only raise it. Predictions are cross-fitted by game: each ball is scored by a
model that never saw its game.

Physics checks: (1) fly-ball distance per 1% of air density, against Alan Nathan's
estimate of about a third of a foot per degree Fahrenheit, and per 1 mph of wind;
(2) home-run probability per 1% of air density, against the roughly 1% per degree found
by Nathan and by Callahan et al. (2023).

Inputs: the --season and --metars folders used by fa_2026_analysis.py, and optionally
  --hits, the unzipped pitchwx_hits_2026 folder (hit_locations_2026.parquet,
  player_names_2026.csv).
Outputs (in --out): weather_woba_batters_2026.csv, weather_woba_pitchers_2026.csv,
  weather_woba_balls_2026.parquet, weather_woba_checks.txt

Usage:
    python scripts/weather_woba_2026.py --season pitchwx_fa_2026 --metars pitchwx_metars \
        --hits pitchwx_hits_2026 --out outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fa_2026_analysis import game_air, load_metars  # noqa: E402

K = np.sqrt(0.5)
# MLB game-feed wind direction -> (out toward CF, across toward the right-field side)
WIND_DIR = {"Out To CF": (1, 0), "Out To LF": (K, -K), "Out To RF": (K, K),
            "In From CF": (-1, 0), "In From LF": (-K, K), "In From RF": (-K, -K),
            "L To R": (0, 1), "R To L": (0, -1)}
HOME_X, HOME_Y = 125.42, 198.27          # home plate in Statcast hit coordinates
MIN_PA = 300
SEED = 7
KEYS = ["game_pk", "at_bat_number", "pitch_number"]


def wind_components(s: pd.Series) -> pd.DataFrame:
    """'16 mph, In From LF' -> out/cross mph. Calm, varies, none or missing -> 0."""
    parts = s.fillna("").str.split(", ", n=1)
    mph = pd.to_numeric(parts.str[0].str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    d = parts.str[1].map(WIND_DIR)
    out = [v[0] if isinstance(v, tuple) else 0.0 for v in d]
    cross = [v[1] if isinstance(v, tuple) else 0.0 for v in d]
    return pd.DataFrame({"wind_out": mph * out, "wind_cross": mph * cross}, index=s.index)


def add_ball_wind(pa: pd.DataFrame) -> pd.DataFrame:
    """Spray angle (degrees, + toward right field) and the wind along each ball's path."""
    x = pa.hc_x.astype(float) - HOME_X
    y = HOME_Y - pa.hc_y.astype(float)
    pa["spray"] = np.degrees(np.arctan2(x, y))
    a = np.radians(pa.spray)
    pa["tailwind"] = pa.wind_out * np.cos(a) + pa.wind_cross * np.sin(a)
    pa["xwind"] = -pa.wind_out * np.sin(a) + pa.wind_cross * np.cos(a)
    return pa


def load(season: Path, metar_dir: Path, hits: Path | None
         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None]:
    p = pd.read_parquet(season / "statcast_2026_regular_season.parquet")
    games = pd.read_csv(season / "game_details_2026.csv")
    air = game_air(games, load_metars(metar_dir, 2026))
    g = games.merge(air[["game_pk", "rho", "air_source"]], on="game_pk")
    g = g.join(wind_components(g.mlb_wind))
    g["closed"] = g.roof_closed.astype(str).str.lower().eq("true")
    g["park_rho"] = g.groupby("venue_name").rho.transform("mean")
    g["dpark"] = (g.rho / g.park_rho - 1) * 100            # % vs the park's own average
    pa = p[p.woba_denom.eq(1)].merge(
        g[["game_pk", "venue_name", "dpark", "wind_out", "wind_cross", "closed"]], on="game_pk")
    pa["bip"] = (pa.description.eq("hit_into_play") & pa.launch_speed.notna()
                 & pa.launch_angle.notna())
    top = pa.inning_topbot.str.lower().eq("top")
    pa["bat_team"] = np.where(top, pa.away_team, pa.home_team)
    pa["pit_team"] = np.where(top, pa.home_team, pa.away_team)
    names = None
    if hits is not None:
        h = pd.read_parquet(hits / "hit_locations_2026.parquet", columns=KEYS + ["hc_x", "hc_y"])
        pa = add_ball_wind(pa.merge(h.drop_duplicates(KEYS), on=KEYS, how="left"))
        n = pd.read_csv(hits / "player_names_2026.csv")
        names = n.drop_duplicates("mlbam_id").set_index("mlbam_id").name
    return pa, g, names


def wind_cols(b: pd.DataFrame) -> list[str]:
    return ["tailwind", "xwind"] if "tailwind" in b else ["wind_out", "wind_cross"]


def design(b: pd.DataFrame, parks: list[str]) -> tuple[pd.DataFrame, list[int]]:
    """Model inputs and their monotonic constraints (-1 = can only lower the value)."""
    cols = {"ev": (b.launch_speed, 0), "la": (b.launch_angle, 0),
            "rhb": (b.stand.eq("R").astype(int), 0),
            "park": (pd.Series(pd.Categorical(b.venue_name, categories=parks).codes,
                               index=b.index), 0),
            "dpark": (b.dpark, -1)}
    if "spray" in b:
        cols["spray"] = (b.spray, 0)
    w1, w2 = wind_cols(b)
    cols[w1], cols[w2] = (b[w1], 1), (b[w2], 0)
    X = pd.DataFrame({k: v.to_numpy(dtype=float) for k, (v, _) in cols.items()})
    return X, [m for _, m in cols.values()]


def crossfit(b: pd.DataFrame, parks: list[str], target: str, classifier: bool = False,
             scenarios: dict[str, dict] | None = None, seed: int = SEED,
             shuffle: bool = False) -> dict[str, np.ndarray]:
    """Out-of-fold predictions for the actual weather and each counterfactual scenario."""
    X, mono = design(b, parks)
    y = b[target].to_numpy(dtype=float)
    scenarios = {"actual": {}, **(scenarios or {})}
    out = {k: np.zeros(len(b)) for k in scenarios}
    folds = GroupKFold(n_splits=5, shuffle=shuffle, random_state=seed if shuffle else None)
    top = 1.0 if classifier else y.max()      # a home run's wOBA value: the most a ball is worth
    for train, test in folds.split(X, y, b.game_pk):
        kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
                  l2_regularization=1.0, categorical_features=[X.columns.get_loc("park")],
                  monotonic_cst=mono, random_state=seed, early_stopping=False)
        if classifier:
            m = HistGradientBoostingClassifier(**kw).fit(X.iloc[train], y[train])
        else:
            # Fractional logit: each ball's value as a share of a home run's, fitted with
            # log-loss (one copy weighted by the share, one by the rest), so every
            # prediction stays between 0 and a home run's value.
            share = np.clip(y[train] / top, 0, 1)
            n = len(train)
            m = HistGradientBoostingClassifier(**kw).fit(
                pd.concat([X.iloc[train], X.iloc[train]]), np.r_[np.ones(n), np.zeros(n)],
                sample_weight=np.r_[share, 1 - share])
        for name, change in scenarios.items():
            Xt = X.iloc[test].copy()
            for col, v in change.items():
                Xt[col] = v(Xt[col]) if callable(v) else v
            out[name][test] = top * m.predict_proba(Xt)[:, 1]
    return out


def ols_boot(f: pd.DataFrame, X: pd.DataFrame, y: str, terms: list[str]
             ) -> dict[str, tuple[float, float, float]]:
    """OLS coefficients for `terms`, with 95% intervals from a bootstrap by game."""
    A, yv = X.to_numpy(dtype=float), f[y].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    j = [X.columns.get_loc(t) for t in terms]
    rng = np.random.default_rng(SEED)
    rows = pd.Series(np.arange(len(f))).groupby(f.game_pk.to_numpy()).apply(np.array)
    boots = []
    for _ in range(300):
        take = np.concatenate(rows.iloc[rng.integers(0, len(rows), len(rows))].to_numpy())
        bb, *_ = np.linalg.lstsq(A[take], yv[take], rcond=None)
        boots.append(bb[j])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {t: (beta[k], lo[i], hi[i]) for i, (t, k) in enumerate(zip(terms, j, strict=True))}


def physics_checks(b: pd.DataFrame, parks: list[str]) -> list[str]:
    lines = []
    # 1) Distance of well-hit fly balls vs. air density and wind, outdoor games, park effects.
    f = b[~b.closed & b.la.between(20, 35) & (b.ev >= 95) & b.hit_distance_sc.notna()].copy()
    w1, w2 = wind_cols(f)
    if "spray" in f:
        f = f[f.spray.notna()]
    X = pd.get_dummies(f.venue_name, drop_first=True, dtype=float)
    X["ev"], X["ev2"] = f.ev - 100, (f.ev - 100) ** 2
    X["la"], X["la2"] = f.la - 27, (f.la - 27) ** 2
    if "spray" in f:
        X["spray"], X["spray2"] = f.spray, f.spray ** 2
    X["dpark"], X[w1], X[w2], X["const"] = f.dpark, f[w1], f[w2], 1.0
    c = ols_boot(f, X, "hit_distance_sc", ["dpark", w1])
    label = "tailwind along the ball's path" if w1 == "tailwind" else "wind blowing out"
    lines.append(f"Fly-ball distance (LA 20-35, EV>=95, outdoor, n={len(f):,}):")
    lines.append(f"  per 1% denser air: {c['dpark'][0]:+.2f} ft "
                 f"(95% CI {c['dpark'][1]:+.2f} to {c['dpark'][2]:+.2f})")
    lines.append("  physics benchmark: about -1.8 ft (1/3 ft per deg F; 1% density ~ 5.3 deg F)")
    lines.append(f"  per 1 mph of {label}: {c[w1][0]:+.2f} ft "
                 f"(95% CI {c[w1][1]:+.2f} to {c[w1][2]:+.2f})")
    lines.append("  physics benchmark: nearly 19 ft for a 5 mph tailwind (about 3.8 ft per mph)")
    # 2) Home-run probability vs. air density, from a cross-fitted classifier.
    b = b.assign(hr=b.events.eq("home_run").astype(int))
    hr = crossfit(b, parks, "hr", classifier=True,
                  scenarios={"dense": {"dpark": lambda s: s + 1},
                             "thin": {"dpark": lambda s: s - 1}})
    o = ~b.closed.to_numpy()
    per_pct = (hr["dense"][o].sum() - hr["thin"][o].sum()) / 2 / hr["actual"][o].sum() * 100
    lines.append(f"Home runs per 1% denser air (outdoor batted balls): {per_pct:+.1f}%")
    lines.append("  physics benchmark: about -5.3% (1% fewer home runs per deg F cooler)")
    return lines


def credits(b: pd.DataFrame, parks: list[str], seed: int = SEED, shuffle: bool = False
            ) -> pd.DataFrame:
    """Per-ball weather credit (total, air, wind), centered within each park."""
    calm = dict.fromkeys(wind_cols(b), 0.0)
    pred = crossfit(b, parks, "woba_value", seed=seed, shuffle=shuffle,
                    scenarios={"neutral": {"dpark": 0.0, **calm}, "no_wind": calm})
    c = pd.DataFrame({"x_actual": pred["actual"], "x_neutral": pred["neutral"],
                      "credit": pred["actual"] - pred["neutral"],
                      "credit_wind": pred["actual"] - pred["no_wind"]}, index=b.index)
    c["credit_air"] = c.credit - c.credit_wind
    # Center within each park, so the baseline is the park's typical weather (its usual wind
    # included) and every park's credits sum to zero. Climate stays with the park factor.
    for col in ("credit", "credit_air", "credit_wind"):
        c[col] -= c[col].groupby(b.venue_name).transform("mean")
    return c


def player_table(pa: pd.DataFrame, who: str, team: str) -> pd.DataFrame:
    t = pa.groupby(who).agg(PA=("woba_denom", "sum"), woba=("woba_value", "mean"),
                            credit=("credit", "sum"), air=("credit_air", "sum"),
                            wind=("credit_wind", "sum"), BIP=("bip", "sum"),
                            team=(team, lambda s: s.value_counts().index[0]))
    t = t[t.PA >= MIN_PA].copy()
    t["wxOBA"] = (t.woba - t.credit / t.PA).round(3)
    t["wOBA"] = t.woba.round(3)
    # wOBA points (thousandths) per PA; positive = the weather raised wOBA (helped hitters)
    for c in ("credit", "air", "wind"):
        t[c] = (t[c] / t.PA * 1000).round(1)
    t = t.rename(columns={"credit": "weather_pts", "air": "air_pts", "wind": "wind_pts"})
    return t[["team", "PA", "BIP", "wOBA", "wxOBA", "weather_pts", "air_pts", "wind_pts"]
             ].sort_values("weather_pts", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=Path, required=True)
    ap.add_argument("--metars", type=Path, required=True)
    ap.add_argument("--hits", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pa, g, names = load(a.season, a.metars, a.hits)
    b = pa[pa.bip].rename(columns={"launch_speed": "ev", "launch_angle": "la"}).copy()
    b["launch_speed"], b["launch_angle"] = b.ev, b.la
    parks = sorted(b.venue_name.unique())
    print(f"plate appearances {len(pa):,}; batted balls {len(b):,}; games {b.game_pk.nunique():,}")
    print("air source by game:", g.drop_duplicates("game_pk").air_source.value_counts().to_dict())
    if "spray" in b:
        print(f"batted balls with hit coordinates: {b.spray.notna().mean():.2%}")

    b = b.join(credits(b, parks))
    for c in ("credit", "credit_air", "credit_wind"):
        pa[c] = 0.0
        pa.loc[b.index, c] = b[c]

    checks = physics_checks(b, parks)
    # calibration: model vs. actual wOBA on contact by air-density decile (outdoor)
    o = b[~b.closed].copy()
    o["decile"] = pd.qcut(o.dpark, 10, labels=False)
    cal = o.groupby("decile").agg(dpark=("dpark", "mean"), actual=("woba_value", "mean"),
                                  model=("x_actual", "mean"), n=("woba_value", "size"))
    checks += ["", "Calibration by air-density decile (outdoor batted balls):",
               cal.round(3).to_string()]
    if "tailwind" in b:
        o["tail_bin"] = pd.cut(o.tailwind, [-40, -8, -3, 3, 8, 40])
        cal = o[o.la.between(20, 50)].groupby("tail_bin", observed=True).agg(
            tailwind=("tailwind", "mean"), actual=("woba_value", "mean"),
            model=("x_actual", "mean"), n=("woba_value", "size"))
        checks += ["", "Calibration by tailwind, outdoor fly balls (LA 20-50):",
                   cal.round(3).to_string()]
    checks += ["", f"Per-ball weather credit, wOBA points: SD {b.credit.std() * 1000:.0f}"]

    # Stability: refit with different folds and seed; how much do player effects move?
    pa["credit_alt"] = 0.0
    pa.loc[b.index, "credit_alt"] = credits(b, parks, seed=SEED + 1, shuffle=True).credit
    for who in ("batter", "pitcher"):
        t = pa.groupby(who).agg(PA=("woba_denom", "sum"), c1=("credit", "sum"),
                                c2=("credit_alt", "sum"))
        t = t[t.PA >= MIN_PA]
        r = np.corrcoef(t.c1 / t.PA, t.c2 / t.PA)[0, 1]
        d = ((t.c1 - t.c2) / t.PA * 1000).abs()
        checks.append(f"Refit stability, {who}s: r = {r:.3f}; median change "
                      f"{d.median():.2f} points, max {d.max():.2f}")

    bat = player_table(pa, "batter", "bat_team")
    pit = player_table(pa, "pitcher", "pit_team")
    if names is None:
        names = pa.drop_duplicates("pitcher").set_index("pitcher").player_name
    for t in (bat, pit):
        t.insert(0, "name", names.reindex(t.index))
    bat.insert(1, "savant", "https://baseballsavant.mlb.com/savant-player/" + bat.index.astype(str))
    for label, t in (("batters", bat), ("pitchers", pit)):
        w = t.weather_pts
        checks += ["", f"{label} with {MIN_PA}+ PA: n={len(t)}; weather effect SD "
                   f"{w.std():.1f} points (air {t.air_pts.std():.1f}, wind {t.wind_pts.std():.1f}),"
                   f" range {w.min():+.1f} to {w.max():+.1f}; {(w.abs() >= 5).mean():.0%} moved"
                   " 5+ points"]
        t.to_csv(a.out / f"weather_woba_{label}_2026.csv")
    team = pa.groupby("bat_team").agg(PA=("woba_denom", "sum"), credit=("credit", "sum"))
    team = (team.credit / team.PA * 1000).sort_values()
    checks += ["", "Batting-team weather effect, wOBA points per PA:", team.round(1).to_string()]
    keep = ["game_pk", "batter", "pitcher", "venue_name", "ev", "la", "spray", "dpark",
            *wind_cols(b), "woba_value", "x_actual", "x_neutral", "credit", "credit_air",
            "credit_wind"]
    b[[c for c in keep if c in b]].to_parquet(a.out / "weather_woba_balls_2026.parquet")
    text = "\n".join(checks)
    (a.out / "weather_woba_checks.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
