"""wxOBA: wOBA with each ball in play's day-to-day weather luck removed.

A model f estimates what a ball in play is usually worth (in wOBA units) from how it was
hit, where, and the weather it flew through. Each ball's weather credit is its value in
the weather it actually met minus its average value across the weather its park state
actually had that season:

    c_i = f(x_i, w_actual) - mean over that season's games g of the park state of f(x_i, w_g)
    wxOBA = wOBA - (sum of c_i) / PA

The baseline is the park state's empirical weather distribution for the ball's own season,
not a single "typical day", so ground balls (whose value barely depends on weather) get
credits near zero, the park's usual wind is part of its baseline, and credits are centered
within each park state and season without any post-hoc shift. With several seasons loaded,
air density is still measured against the park state's average over all of them, so the
model sees the same physics every season; only the baseline is per season. The average is
taken over --baseline-points of that season's games, picked by systematic sampling along
air density (see baseline_weather). A park state is
a park with its roof open (or no roof), or the same park with its roof closed, so roof
decisions stay out of the credits.
Altitude and climate stay in park factors; removing them here too would count them twice.

Headline wxOBA uses air density only, which is checked against published ball-flight
physics. An experimental version adds wind, using MLB's game-feed wind reading measured
along each ball's path and scaled by how well that reading tracks fly-ball carry at each
park (park-specific slopes with empirical-Bayes shrinkage, estimated within training folds,
negative slopes set to zero).

f is a gradient-boosted fractional logit (each ball's value as a share of a home run's,
fitted with log-loss; Papke & Wooldridge, 1996), with denser air constrained to lower a
ball's value and an effective tailwind constrained to raise it. It is bagged: each of
--reps replicates draws a new 5-fold split grouped by game, bootstraps the training games,
and scores the held-out fold. Credits are averaged over replicates, and their spread gives
each player's 95% range.

Inputs (--data: folders holding these files for each year in --years):
  statcast_<year>_regular_season.parquet or statcast_<year>_pa.parquet, game_details_<year>.csv
  hit_locations_<year>.parquet (if hc_x isn't in the Statcast file), player_names_<year>.csv
  metars_<year>.csv and venue_stations*.csv, here or in --metars
  2026: notebooks/colab_fa_2026_pull.py, colab_metar_pull.py, colab_hit_locations_2026.py.
  2022-2025: notebooks/colab_wxoba_seasons_pull.py (one zip per season).
Outputs (in --out): wxoba_batters.csv, wxoba_pitchers.csv, wxoba_balls.parquet,
  wxoba_checks.txt

Usage:
    python scripts/wxoba.py --years 2026 --data pitchwx_fa_2026 pitchwx_hits_2026 \
        --metars pitchwx_metars --out outputs
    python scripts/wxoba.py --years 2022 2023 2024 2025 2026 --data pitchwx_wxoba_20* \
        pitchwx_fa_2026 pitchwx_hits_2026 --metars pitchwx_metars --out outputs
    Add --wind-reps 0 to skip the experimental wind model (about half the run time).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fa_2026_analysis import game_air, load_metars  # noqa: E402

from pitchwx.ingest.gamefeed import roof_closed_flag  # noqa: E402

K = np.sqrt(0.5)
# MLB game-feed wind direction -> (out toward CF, across toward the right-field side)
WIND_DIR = {"Out To CF": (1, 0), "Out To LF": (K, -K), "Out To RF": (K, K),
            "In From CF": (-1, 0), "In From LF": (-K, K), "In From RF": (-K, -K),
            "L To R": (0, 1), "R To L": (0, -1)}
HOME_X, HOME_Y = 125.42, 198.27          # home plate in Statcast hit coordinates
KEYS = ["game_pk", "at_bat_number", "pitch_number"]
MIN_GAMES = 20       # games a venue needs in a season; drops neutral sites
MIN_PA = 300
SEED = 7
STRIKEOUTS = {"strikeout", "strikeout_double_play"}
WALKS = {"walk", "hit_by_pitch"}
TREES = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
             l2_regularization=1.0, early_stopping=False)


# ---------------------------------------------------------------- data
def wind_components(s: pd.Series) -> pd.DataFrame:
    """'16 mph, In From LF' -> out/cross mph. Calm, varies, none or missing -> 0."""
    parts = s.fillna("").str.split(", ", n=1)
    mph = pd.to_numeric(parts.str[0].str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    d = parts.str[1].map(WIND_DIR)
    out = [v[0] if isinstance(v, tuple) else 0.0 for v in d]
    cross = [v[1] if isinstance(v, tuple) else 0.0 for v in d]
    return pd.DataFrame({"wind_out": mph * out, "wind_cross": mph * cross}, index=s.index)


def add_ball_wind(pa: pd.DataFrame) -> pd.DataFrame:
    """Spray angle (degrees, + toward right field) and the wind along each ball's path.

    hc_x/hc_y are where the ball was fielded or landed (projected for home runs), so on
    wind-pushed balls the angle already carries a little of the wind's effect.
    """
    x = pa.hc_x.astype(float) - HOME_X
    y = HOME_Y - pa.hc_y.astype(float)
    pa["spray"] = np.degrees(np.arctan2(x, y))
    a = np.radians(pa.spray)
    pa["tailwind"] = pa.wind_out * np.cos(a) + pa.wind_cross * np.sin(a)
    pa["xwind"] = -pa.wind_out * np.sin(a) + pa.wind_cross * np.cos(a)
    return pa


def find(folders: list[Path], name: str) -> Path | None:
    return next((f / name for f in folders if (f / name).exists()), None)


def load(years: list[int], folders: list[Path], metar_dir: Path | None
         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Plate appearances and games for every season, with park states and game weather."""
    pas, games, names = [], [], []
    for y in years:
        sc = (find(folders, f"statcast_{y}_regular_season.parquet")
              or find(folders, f"statcast_{y}_pa.parquet"))
        gd = find(folders, f"game_details_{y}.csv")
        if sc is None or gd is None:
            raise SystemExit(f"missing Statcast (statcast_{y}_*.parquet) or game_details_{y}.csv")
        p = pd.read_parquet(sc)
        gm = pd.read_csv(gd)
        mf = find(([metar_dir] if metar_dir else []) + list(folders), f"metars_{y}.csv")
        metars = load_metars(mf.parent, y) if mf else None
        if metars is None:
            print(f"  {y}: no METARs, so standard pressure and 50% humidity are assumed")
        g = gm.merge(game_air(gm, metars)[["game_pk", "rho", "air_source"]], on="game_pk")
        g = g[g.venue_id.notna()]
        g = g[g.groupby("venue_id").game_pk.transform("size") >= MIN_GAMES].copy()
        g = g.join(wind_components(g.mlb_wind))
        g["closed"] = roof_closed_flag(g.roof_closed)  # unknown falls back to outdoor
        g["season"] = y
        if "hc_x" not in p.columns:
            hl = find(folders, f"hit_locations_{y}.parquet")
            if hl is None:
                raise SystemExit(f"no hit coordinates for {y}: add hit_locations_{y}.parquet")
            h = pd.read_parquet(hl, columns=KEYS + ["hc_x", "hc_y"]).drop_duplicates(KEYS)
            p = p.merge(h, on=KEYS, how="left")
        pas.append(p[p.woba_denom.eq(1)])
        games.append(g)
        nm = find(folders, f"player_names_{y}.csv")
        if nm is not None:
            names.append(pd.read_csv(nm))
    g = pd.concat(games, ignore_index=True)
    g["venue_id"] = g.venue_id.astype(int)
    g["state"] = g.venue_id.astype(str) + np.where(g.closed, "c", "o")
    latest = g.sort_values("season").groupby("venue_id").venue_name.last()
    g["state_name"] = g.venue_id.map(latest) + np.where(g.closed, " (roof closed)", "")
    # air density relative to the park state's average across all loaded seasons
    g["dair"] = (g.rho / g.groupby("state").rho.transform("mean") - 1) * 100
    cols = ["game_pk", "season", "state", "state_name", "closed", "dair", "wind_out",
            "wind_cross", "air_source"]
    pa = pd.concat(pas, ignore_index=True).merge(g[cols], on="game_pk")
    pa["bip"] = (pa.description.eq("hit_into_play") & pa.launch_speed.notna()
                 & pa.launch_angle.notna())
    top = pa.inning_topbot.str.lower().eq("top")
    pa["bat_team"] = np.where(top, pa.away_team, pa.home_team)
    pa["pit_team"] = np.where(top, pa.home_team, pa.away_team)
    pa = add_ball_wind(pa)
    if names:
        n = pd.concat(names).drop_duplicates("mlbam_id").set_index("mlbam_id").name
    else:
        n = pd.Series(dtype=object)
    pitcher_names = pa.drop_duplicates("pitcher").set_index("pitcher").player_name
    n = n.combine_first(pitcher_names)
    return pa, g, n


# ---------------------------------------------------------------- model
class Design:
    """Turns balls (and, for the baseline, other games' weather) into model inputs."""

    def __init__(self, b: pd.DataFrame, states: list[str], seasons: list[int], wind: bool):
        self.wind = wind
        self.base = np.column_stack([
            b.launch_speed.to_numpy(dtype=float), b.launch_angle.to_numpy(dtype=float),
            b.stand.eq("R").to_numpy(dtype=float), b.spray.to_numpy(dtype=float),
            pd.Categorical(b.state, categories=states).codes.astype(float),
            pd.Categorical(b.season, categories=seasons).codes.astype(float)])
        self.state = b.state.to_numpy()
        self.spray = np.radians(b.spray.to_numpy(dtype=float))
        self.mono = [0, 0, 0, 0, 0, 0, -1] + ([1, 0] if wind else [])
        self.cats = [4, 5]

    def matrix(self, rows: np.ndarray, dair: np.ndarray, out: np.ndarray, cross: np.ndarray,
               k: dict | None) -> np.ndarray:
        """Inputs for balls `rows` in weather (dair, out, cross), one weather per row."""
        X = [self.base[rows], dair[:, None]]
        if self.wind:
            kk = pd.Series(self.state[rows]).map(k).fillna(0.0).to_numpy()
            a = self.spray[rows]
            tail = (out * np.cos(a) + cross * np.sin(a)) * kk
            xw = (-out * np.sin(a) + cross * np.cos(a)) * kk
            X += [tail[:, None], xw[:, None]]
        return np.hstack(X)


def fit(X: np.ndarray, share: np.ndarray, w: np.ndarray, mono: list[int], cats: list[int],
        seed: int) -> HistGradientBoostingClassifier:
    """Fractional logit: one copy weighted by the share of a home run's value, one by the rest.

    Copies with zero weight (an out's home-run copy, a home run's other copy, and every ball
    from a game the bootstrap left out) are dropped: they add nothing to the fit, but would
    otherwise count toward min_samples_leaf and slow it down.
    """
    n = len(X)
    sw = np.r_[share * w, (1 - share) * w]
    keep = sw > 0
    m = HistGradientBoostingClassifier(**TREES, monotonic_cst=mono, categorical_features=cats,
                                       random_state=seed)
    return m.fit(np.vstack([X, X])[keep], np.r_[np.ones(n), np.zeros(n)][keep],
                 sample_weight=sw[keep])


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return beta, se


def flyball_sample(b: pd.DataFrame) -> pd.Series:
    return (~b.closed & b.launch_angle.between(20, 35) & (b.launch_speed >= 95)
            & b.hit_distance_sc.notna() & b.spray.notna())


def distance_controls(d: pd.DataFrame) -> list[np.ndarray]:
    ev, la = d.launch_speed.to_numpy(float) - 100, d.launch_angle.to_numpy(float) - 27
    sp = d.spray.to_numpy(float)
    return [np.ones(len(d)), ev, ev ** 2, la, la ** 2, sp, sp ** 2]


def wind_reliability(b: pd.DataFrame, min_n: int = 100) -> tuple[dict, pd.DataFrame]:
    """How well MLB's wind reading tracks carry at each open-air park state.

    Per state, fly-ball distance is regressed on the tailwind along the ball's path (with
    exit velocity, launch angle, spray angle, air density and crosswind as controls). The
    slopes are shrunk toward their random-effects mean (DerSimonian-Laird), negative ones
    are set to zero, and k = shrunk slope / mean slope scales that state's wind.
    """
    d = b[flyball_sample(b)]
    rows = []
    for s, x in d.groupby("state"):
        if len(x) < min_n or x.tailwind.std() < 2:
            continue
        cols = distance_controls(x) + [x.dair.to_numpy(float), x.xwind.to_numpy(float)]
        cols += [x.season.eq(v).to_numpy(float) for v in sorted(x.season.unique())[1:]]
        cols.append(x.tailwind.to_numpy(float))
        beta, se = ols(np.column_stack(cols), x.hit_distance_sc.to_numpy(float))
        rows.append((s, len(x), beta[-1], se[-1]))
    t = pd.DataFrame(rows, columns=["state", "n", "slope", "se"])
    open_states = b.loc[~b.closed, "state"].unique()
    if len(t) < 2:
        return dict.fromkeys(open_states, 1.0), t
    wi = 1 / t.se ** 2
    mu_fe = (wi * t.slope).sum() / wi.sum()
    q = (wi * (t.slope - mu_fe) ** 2).sum()
    tau2 = max(0.0, (q - (len(t) - 1)) / (wi.sum() - (wi ** 2).sum() / wi.sum()))
    ws = 1 / (t.se ** 2 + tau2)
    mu = (ws * t.slope).sum() / ws.sum()
    t["shrunk"] = mu + tau2 / (tau2 + t.se ** 2) * (t.slope - mu)
    t["k"] = np.clip(t.shrunk, 0, None) / mu if mu > 0 else 0.0
    k = dict.fromkeys(open_states, 1.0 if mu > 0 else 0.0)   # too few balls: pooled slope
    k.update(dict(zip(t.state, t.k, strict=True)))
    return k, t.assign(mean_slope=mu, tau=np.sqrt(tau2))


def baseline_weather(wx: np.ndarray, points: int, rng: np.random.Generator) -> np.ndarray:
    """Games (rows of dair, wind_out, wind_cross) standing in for one park state's season.

    Systematic sampling: the games are sorted by air density and every (n / points)-th one
    is taken from a random start. Every game has the same chance of being used, so averages
    over replicates converge on the average over all games, and the picks always spread
    across the season's range of air density, which makes each replicate far less noisy
    than a simple random sample. Each pick is a real game, so air and wind stay paired.
    With no more games than points, every game is used.
    """
    n = len(wx)
    if n <= points:
        return wx
    order = np.argsort(wx[:, 0], kind="stable")
    pos = rng.uniform(0, n / points) + np.arange(points) * (n / points)
    return wx[order[np.minimum(pos.astype(int), n - 1)]]


def ensemble(b: pd.DataFrame, g: pd.DataFrame, wind: bool, reps: int, points: int,
             seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-replicate model values in actual weather, and in the park state's weather.

    Each replicate: a new 5-fold split grouped by game and a bootstrap of the training games.
    The baseline scores each held-out ball in its park state's weather for its own season
    (see baseline_weather).
    """
    states, seasons = sorted(g.state.unique()), sorted(g.season.unique())
    D = Design(b, states, seasons, wind)
    top = b.woba_value.max()
    share = np.clip(b.woba_value.to_numpy(dtype=float) / top, 0, 1)
    gpk = b.game_pk.to_numpy()
    own = (b.dair.to_numpy(float), b.wind_out.to_numpy(float), b.wind_cross.to_numpy(float))
    by_cell = {c: x[["dair", "wind_out", "wind_cross"]].to_numpy(float)
               for c, x in g.groupby(["state", "season"])}
    cells = list(zip(D.state, b.season.to_numpy(), strict=True))
    cell_id, cell_keys = pd.factorize(pd.Series(cells))
    actual, base = np.zeros((reps, len(b))), np.zeros((reps, len(b)))
    for r in range(reps):
        t0 = time.time()
        rng = np.random.default_rng(seed + r)
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=seed + r)
        for train, test in folds.split(D.base, groups=gpk):
            ug = np.unique(gpk[train])
            counts = pd.Series(rng.choice(ug, len(ug))).value_counts()
            w = pd.Series(gpk[train]).map(counts).fillna(0).to_numpy()
            k = None
            if wind:                       # park wind reliability from training games only
                k, _ = wind_reliability(b.iloc[train][w > 0])
            Xtr = D.matrix(train, *(o[train] for o in own), k)
            m = fit(Xtr, share[train], w, D.mono, D.cats, seed + r)
            actual[r, test] = m.predict_proba(D.matrix(test, *(o[test] for o in own), k))[:, 1]
            # baseline: each held-out ball in its park state's weather that season
            parts, owners, sizes = [], [], []
            ct = cell_id[test]
            for c in np.unique(ct):
                rows_ = test[ct == c]
                pick = baseline_weather(by_cell[tuple(cell_keys[c])], points, rng)
                ng = len(pick)
                rr = np.repeat(rows_, ng)
                tiled = np.tile(pick, (len(rows_), 1))
                parts.append(D.matrix(rr, tiled[:, 0], tiled[:, 1], tiled[:, 2], k))
                owners.append(rows_)
                sizes.append(ng)
            pred = m.predict_proba(np.vstack(parts))[:, 1]
            at = 0
            for rows_, ng in zip(owners, sizes, strict=True):
                base[r, rows_] = pred[at:at + len(rows_) * ng].reshape(len(rows_), ng).mean(1)
                at += len(rows_) * ng
        print(f"    {'wind' if wind else 'air'} replicate {r + 1}/{reps} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return actual * top, base * top


# ---------------------------------------------------------------- checks
def physics_checks(b: pd.DataFrame, g: pd.DataFrame) -> list[str]:
    lines = []
    d = b[flyball_sample(b)]
    fe = pd.get_dummies(d.state, drop_first=True, dtype=float).to_numpy()
    sea = pd.get_dummies(d.season, drop_first=True, dtype=float).to_numpy()
    X = np.column_stack(distance_controls(d) + [fe, sea, d.xwind.to_numpy(float),
                                                d.dair.to_numpy(float),
                                                d.tailwind.to_numpy(float)])
    y = d.hit_distance_sc.to_numpy(float)
    beta, _ = ols(X, y)
    rng = np.random.default_rng(SEED)
    rows = pd.Series(np.arange(len(d))).groupby(d.game_pk.to_numpy()).apply(np.array).to_numpy()
    boots = []
    for _ in range(300):
        take = np.concatenate(rows[rng.integers(0, len(rows), len(rows))])
        bb, *_ = np.linalg.lstsq(X[take], y[take], rcond=None)
        boots.append(bb[-2:])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    lines += [f"Fly-ball distance (LA 20-35, EV>=95, outdoor, n={len(d):,}; park-state effects):",
              f"  per 1% denser air: {beta[-2]:+.2f} ft (95% CI {lo[0]:+.2f} to {hi[0]:+.2f});"
              " physics benchmark about -1.8 ft",
              f"  per 1 mph tailwind (MLB reading, all parks): {beta[-1]:+.2f} ft "
              f"(95% CI {lo[1]:+.2f} to {hi[1]:+.2f}); physics benchmark about +3.8 ft"]
    # home runs per 1% denser air: one cross-fitted air-only classifier
    states, seasons = sorted(g.state.unique()), sorted(g.season.unique())
    D = Design(b, states, seasons, wind=False)
    hr = b.events.eq("home_run").to_numpy(int)
    own = (b.dair.to_numpy(float), b.wind_out.to_numpy(float), b.wind_cross.to_numpy(float))
    dense, thin, act = (np.zeros(len(b)) for _ in range(3))
    for train, test in GroupKFold(n_splits=5).split(D.base, groups=b.game_pk):
        m = HistGradientBoostingClassifier(**TREES, monotonic_cst=D.mono,
                                           categorical_features=D.cats, random_state=SEED)
        m.fit(D.matrix(train, *(o[train] for o in own), None), hr[train])
        for arr, shift in ((act, 0), (dense, 1), (thin, -1)):
            arr[test] = m.predict_proba(D.matrix(test, own[0][test] + shift, own[1][test],
                                                 own[2][test], None))[:, 1]
    o = ~b.closed.to_numpy()
    per = (dense[o].sum() - thin[o].sum()) / 2 / act[o].sum() * 100
    lines.append(f"Home runs per 1% denser air (outdoor): {per:+.1f}%; benchmark about -5.3%")
    return lines


def k_bb_check(pa: pd.DataFrame) -> list[str]:
    """Game-level K% and BB% vs. air density, within park state, PA-weighted."""
    gm = pa.groupby("game_pk").agg(PA=("woba_denom", "size"),
                                   K=("events", lambda e: e.isin(STRIKEOUTS).sum()),
                                   BB=("events", lambda e: e.isin(WALKS).sum()),
                                   state=("state", "first"), dair=("dair", "first"))
    lines = ["Strikeouts and walks vs. air density (game level, within park state):"]
    wt = gm.PA.astype(float)
    wsum = wt.groupby(gm.state).transform("sum")
    x = (gm.dair - (gm.dair * wt).groupby(gm.state).transform("sum") / wsum).to_numpy(float)
    w = wt.to_numpy()
    for col in ("K", "BB"):
        rate = gm[col] / gm.PA * 100
        y = (rate - (rate * wt).groupby(gm.state).transform("sum") / wsum).to_numpy(float)
        beta = np.sum(w * x * y) / np.sum(w * x * x)
        e = y - beta * x
        se = np.sqrt(np.sum((w * x * e) ** 2)) / np.sum(w * x * x)   # robust (HC0)
        lines.append(f"  {col}%: {beta:+.3f} points per 1% denser air "
                     f"(95% CI {beta - 1.96 * se:+.3f} to {beta + 1.96 * se:+.3f}); "
                     f"{len(gm):,} games")
    return lines


# ---------------------------------------------------------------- players
def player_table(pa: pd.DataFrame, ball_idx: np.ndarray, air: np.ndarray, windc: np.ndarray,
                 who: str, team: str, names: pd.Series) -> pd.DataFrame:
    """air, windc: per-replicate credits (reps x balls) from the air and wind models.
    windc is None when the wind model was skipped; its columns are then left empty."""
    keys = pa.loc[ball_idx, [who, "season"]].reset_index(drop=True)
    tot_air = pd.DataFrame(air.T).groupby([keys[who], keys.season]).sum()
    tot_wind = (pd.DataFrame(windc.T).groupby([keys[who], keys.season]).sum()
                if windc is not None else None)
    t = pa.groupby([who, "season"]).agg(PA=("woba_denom", "sum"), BIP=("bip", "sum"),
                                        woba=("woba_value", "mean"),
                                        team=(team, lambda s: s.value_counts().index[0]))
    t = t[t.PA >= MIN_PA]
    a = tot_air.reindex(t.index).fillna(0).to_numpy() / t.PA.to_numpy()[:, None] * 1000
    if tot_wind is not None:
        wv = tot_wind.reindex(t.index).fillna(0).to_numpy() / t.PA.to_numpy()[:, None] * 1000
        exp_pts = wv.mean(1)
    else:
        exp_pts = np.full(len(t), np.nan)
    t = t.assign(air_pts=a.mean(1), air_sd=a.std(1, ddof=1), exp_pts=exp_pts)
    t["air_lo"], t["air_hi"] = t.air_pts - 1.96 * t.air_sd, t.air_pts + 1.96 * t.air_sd
    t["wxOBA"] = t.woba - t.air_pts / 1000
    t["wind_pts"] = t.exp_pts - t.air_pts
    t["wxOBA_wind"] = t.woba - t.exp_pts / 1000
    t = t.reset_index()
    t.insert(0, "name", t[who].map(names))
    out = t[["season", who, "name", "team", "PA", "BIP", "woba", "wxOBA", "air_pts", "air_lo",
             "air_hi", "wind_pts", "wxOBA_wind"]].rename(columns={"woba": "wOBA"})
    for c in ("wOBA", "wxOBA", "wxOBA_wind"):
        out[c] = out[c].round(3)
    for c in ("air_pts", "air_lo", "air_hi", "wind_pts"):
        out[c] = out[c].round(1)
    return out.sort_values(["season", "air_pts"], ascending=[True, False])


def stability(pa: pd.DataFrame, ball_idx: np.ndarray, cred: np.ndarray, who: str) -> str:
    """Split-half agreement of player totals across replicates."""
    keys = pa.loc[ball_idx, [who, "season"]].reset_index(drop=True)
    h = len(cred) // 2
    t = pd.DataFrame({"a": cred[:h].mean(0), "b": cred[h:2 * h].mean(0)}).groupby(
        [keys[who], keys.season]).sum()
    n = pa.groupby([who, "season"]).woba_denom.sum().reindex(t.index)
    t = t[n >= MIN_PA].div(n[n >= MIN_PA], axis=0) * 1000
    r = np.corrcoef(t.a, t.b)[0, 1]
    full = 2 * r / (1 + r)
    d = (t.a - t.b).abs()
    return (f"{who}s: split-half r = {r:.3f} ({h} vs {h} replicates; about {full:.3f} for all "
            f"{2 * h}); median gap {d.median():.2f} points, max {d.max():.2f}")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2026])
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--metars", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--baseline-points", type=int, default=16,
                    help="games per park state and season in each replicate's baseline")
    ap.add_argument("--wind-reps", type=int, default=None,
                    help="replicates for the experimental wind model (default --reps; 0 skips it)")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pa, g, names = load(a.years, a.data, a.metars)
    b = pa[pa.bip].copy()
    idx = b.index.to_numpy()
    lines = [f"Seasons {a.years}: plate appearances {len(pa):,}; balls in play {len(b):,}; "
             f"games {b.game_pk.nunique():,}; park states {g.state.nunique()}",
             f"Air source by game: {g.air_source.value_counts().to_dict()}",
             f"Balls in play with hit coordinates: {b.spray.notna().mean():.2%}", ""]

    lines += physics_checks(b, g)
    k_full, kt = wind_reliability(b)
    if "mean_slope" in kt:
        kt["park"] = kt.state.map(g.drop_duplicates("state").set_index("state").state_name)
        lines += ["", "Wind reliability by park (ft per mph tailwind; mean "
                  f"{kt.mean_slope.iloc[0]:.2f}, between-park SD {kt.tau.iloc[0]:.2f}):",
                  kt.sort_values("k", ascending=False)[["park", "n", "slope", "se", "shrunk", "k"]]
                  .round(2).to_string(index=False)]
    lines += [""] + k_bb_check(pa)

    wind_reps = a.reps if a.wind_reps is None else a.wind_reps
    print("fitting air model", flush=True)
    act_a, base_a = ensemble(b, g, False, a.reps, a.baseline_points, a.seed)
    air, windc = act_a - base_a, None
    if wind_reps > 0:
        print("fitting wind model", flush=True)
        act_w, base_w = ensemble(b, g, True, wind_reps, a.baseline_points, a.seed + 1000)
        windc = act_w - base_w

    b["x_actual"], b["credit_air"] = act_a.mean(0), air.mean(0)
    b["credit_wind_model"] = windc.mean(0) if windc is not None else np.nan
    gb, fly = b.launch_angle < 10, b.launch_angle.between(20, 40)
    by_state = b.groupby("state_name").credit_air.mean() * 1000
    lines += ["", "Credits (air model), wOBA points per ball:",
              f"  ground balls (LA<10): mean |credit| {b.credit_air[gb].abs().mean() * 1000:.1f}; "
              f"fly balls (LA 20-40): {b.credit_air[fly].abs().mean() * 1000:.1f}",
              f"  park-state averages: largest |mean| {by_state.abs().max():.2f} "
              f"({by_state.abs().idxmax()})",
              "  season averages: " + ", ".join(
                  f"{y} {v:+.2f}" for y, v in (b.groupby("season").credit_air.mean() * 1000)
                  .items())]
    o = b[~b.closed].copy()
    o["decile"] = pd.qcut(o.dair, 10, labels=False)
    cal = o.groupby("decile").agg(dair=("dair", "mean"), actual=("woba_value", "mean"),
                                  model=("x_actual", "mean"), n=("woba_value", "size"))
    lines += ["", "Calibration by air-density decile (outdoor):", cal.round(3).to_string()]

    lines.append("")
    lines.append("Stability of player totals, air model:")
    for who in ("batter", "pitcher"):
        lines.append("  " + stability(pa, idx, air, who))

    bat = player_table(pa, idx, air, windc, "batter", "bat_team", names)
    pit = player_table(pa, idx, air, windc, "pitcher", "pit_team", names)
    bat.insert(3, "savant", "https://baseballsavant.mlb.com/savant-player/"
               + bat.batter.astype(str))
    for label, t in (("batters", bat), ("pitchers", pit)):
        nz = ((t.air_lo > 0) | (t.air_hi < 0)).mean()
        lines += ["", f"{label} with {MIN_PA}+ PA: n={len(t)}; air effect SD {t.air_pts.std():.1f}"
                  f" points, range {t.air_pts.min():+.1f} to {t.air_pts.max():+.1f}; "
                  f"{nz:.0%} have a 95% range that excludes zero; experimental wind effect SD "
                  + (f"{t.wind_pts.std():.1f}" if windc is not None else "not run")]
        t.to_csv(a.out / f"wxoba_{label}.csv", index=False)
    b[["game_pk", "season", "batter", "pitcher", "state_name", "launch_speed", "launch_angle",
       "spray", "dair", "tailwind", "woba_value", "x_actual", "credit_air",
       "credit_wind_model"]].to_parquet(a.out / "wxoba_balls.parquet")
    text = "\n".join(lines)
    (a.out / "wxoba_checks.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
