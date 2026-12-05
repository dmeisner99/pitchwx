"""Per-reliever weather sensitivity from Coors Field vs. road games.

For each Rockies reliever, pitch type and season (at least 30 pitches and 5 games
both at Coors and on the road), movement at Coors is compared with the pitcher's
own road average, adjusting for spin and velocity with coefficients fitted on
road games. Sensitivity = movement change / air-density change (1.0 = physics).

Seasons are combined per pitcher by inverse-variance weighting. For each pitch
type the script then tests whether relievers differ more than noise allows
(Cochran's Q, DerSimonian-Laird between-pitcher SD) and shrinks each estimate
toward the pitch-type mean (empirical Bayes). Finally it checks whether a
reliever's sensitivity repeats from one season to the next.

Inputs: as for coors_check.py (in --data).
Outputs (in --out): reliever_sensitivity_by_season.csv, reliever_sensitivity.csv,
reliever_heterogeneity.csv

Usage:
    python scripts/reliever_sensitivity.py --data data_out --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import coors_check as cc
import numpy as np
import pandas as pd
from scipy import stats

from pitchwx.analysis import PITCH_GROUPS, clustered_ols, inverse_variance_pool

MIN_GAMES = 5
RELIEF_SHARE = 0.8


def relief_pitches(p: pd.DataFrame) -> pd.DataFrame:
    """Relief appearances by pitchers who pitched in relief in >= 80% of their games."""
    p = p.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    starter = p.groupby("game_pk")["pitcher"].first()
    p = p.assign(relief=p["pitcher"] != p["game_pk"].map(starter))
    share = p.groupby(["pitcher", "game_pk"])["relief"].first().groupby("pitcher").mean()
    return p[p["relief"] & p["pitcher"].map(share >= RELIEF_SHARE)]


def by_season(d: pd.DataFrame) -> pd.DataFrame:
    group = {t: name for name, types in PITCH_GROUPS for t in types}
    d = d.assign(pitch=d["pitch_type"].map(group), coors_i=d["coors"].astype(float))
    d = d[d["pitch"].notna()]
    rows = []
    for pitch, g in d.groupby("pitch"):
        b = clustered_ols(g[~g["coors"]], ["density_pct", "spin_dev", "velo_dev"])["coef"]
        g = g.assign(adj=g["move_pct"] - b["spin_dev"] * g["spin_dev"]
                     - b["velo_dev"] * g["velo_dev"])
        for (pid, season), s in g.groupby(["pitcher", "season"]):
            home, road = s[s["coors"]], s[~s["coors"]]
            if home["game_pk"].nunique() < MIN_GAMES or road["game_pk"].nunique() < MIN_GAMES:
                continue
            fit = clustered_ols(s, ["coors_i"], y_col="adj")
            dens_gap = home["density_pct"].mean() - road["density_pct"].mean()
            rows.append({"pitch": pitch, "pitcher": pid, "name": s["player_name"].iloc[0],
                         "season": season, "games_coors": home["game_pk"].nunique(),
                         "games_road": road["game_pk"].nunique(),
                         "move_gap": fit["coef"]["coors_i"], "move_gap_se": fit["se"]["coors_i"],
                         "density_gap": dens_gap,
                         "sens": fit["coef"]["coors_i"] / dens_gap,
                         "sens_se": fit["se"]["coors_i"] / abs(dens_gap)})
    return pd.DataFrame(rows)


def combine_and_shrink(ps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (pitch, pid), s in ps.groupby(["pitch", "pitcher"]):
        est, se = inverse_variance_pool(list(s["sens"]), list(s["sens_se"]))
        rows.append({"pitch": pitch, "pitcher": pid, "name": s["name"].iloc[0],
                     "seasons": ", ".join(str(x) for x in sorted(s["season"])),
                     "games_coors": s["games_coors"].sum(), "games_road": s["games_road"].sum(),
                     "sens": est, "se": se})
    pp = pd.DataFrame(rows)
    het = []
    for pitch, s in pp.groupby("pitch"):
        w = 1 / s["se"] ** 2
        k, df = len(s), len(s) - 1
        fixed = np.sum(w * s["sens"]) / w.sum()
        q = float(np.sum(w * (s["sens"] - fixed) ** 2))
        tau2 = max(0.0, (q - df) / (w.sum() - (w**2).sum() / w.sum())) if k > 1 else 0.0
        wr = 1 / (s["se"] ** 2 + tau2)
        mu, mu_se = float(np.sum(wr * s["sens"]) / wr.sum()), float(1 / np.sqrt(wr.sum()))
        if tau2 > 0:
            pp.loc[s.index, "shrunk"] = mu + tau2 / (tau2 + s["se"] ** 2) * (s["sens"] - mu)
            pp.loc[s.index, "shrunk_sd"] = np.sqrt(tau2 * s["se"] ** 2 / (tau2 + s["se"] ** 2))
        else:
            pp.loc[s.index, "shrunk"], pp.loc[s.index, "shrunk_sd"] = mu, mu_se
        het.append({"pitch": pitch, "relievers": k, "mean": mu, "mean_se": mu_se,
                    "between_sd": np.sqrt(tau2), "Q": q, "df": df,
                    "p": float(1 - stats.chi2.cdf(q, df)) if df > 0 else np.nan})
    return pp, pd.DataFrame(het).sort_values("relievers", ascending=False)


def stability(ps: pd.DataFrame) -> pd.DataFrame:
    """Pairs of consecutive seasons, each as a deviation from its pitch-type mean."""
    means = {p: np.average(s["sens"], weights=1 / s["sens_se"] ** 2)
             for p, s in ps.groupby("pitch")}
    ps = ps.assign(dev=ps["sens"] - ps["pitch"].map(means)).sort_values("season")
    pairs = []
    for (pitch, _), s in ps.groupby(["pitch", "pitcher"]):
        s = s.reset_index(drop=True)
        for i in range(len(s) - 1):
            if s["season"][i + 1] - s["season"][i] == 1:
                pairs.append({"pitch": pitch, "name": s["name"][i], "season": s["season"][i],
                              "dev": s["dev"][i], "dev_next": s["dev"][i + 1]})
    return pd.DataFrame(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_out"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p, games = cc.load(args.data)
    d = cc.vs_road_baseline(cc.add_density(relief_pitches(p), games, args.data))
    ps = by_season(d)
    pp, het = combine_and_shrink(ps)
    ps.to_csv(args.out / "reliever_sensitivity_by_season.csv", index=False)
    pp.to_csv(args.out / "reliever_sensitivity.csv", index=False)
    het.to_csv(args.out / "reliever_heterogeneity.csv", index=False)

    print(f"{ps['pitcher'].nunique()} relievers, {len(pp)} reliever-pitch combinations")
    print("\nDo relievers differ? (per pitch type)")
    print(het.round(2).to_string(index=False))
    pairs = stability(ps)
    fastballs = pairs[pairs["pitch"].isin(["Four-seam", "Sinker"])]
    for label, sub in [("all pitch types", pairs), ("four-seams and sinkers", fastballs)]:
        r, pv = stats.pearsonr(sub["dev"], sub["dev_next"])
        print(f"Season-to-season repeat, {label}: r = {r:.2f}, p = {pv:.3f}, {len(sub)} pairs")


if __name__ == "__main__":
    main()
