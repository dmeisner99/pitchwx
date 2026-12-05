"""Per-reliever weather sensitivity from Coors Field vs. road games.

For each Rockies reliever, pitch type and season (at least 30 pitches and 5 games
both at Coors and on the road), movement at Coors is compared with the pitcher's
own road average, adjusting for spin and velocity with coefficients fitted on
road games. Sensitivity = movement change / air-density change (1.0 = physics).

Game-clustered standard errors are too small with this few games per reliever,
so they are calibrated with a placebo: the Coors label is shuffled among each
reliever's games (true effect zero) and the spread of the shuffled estimates
sets how much to inflate the standard errors, per pitch type. The same
shuffles give a permutation p-value for "relievers differ". Seasons are then
combined per pitcher by inverse-variance weighting, each estimate is shrunk
toward the pitch-type mean (empirical Bayes), and the script checks whether a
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
N_PERMUTATIONS = 200


def cochran_q(est: pd.Series, se: pd.Series) -> float:
    w = 1 / se**2
    return float(np.sum(w * (est - np.sum(w * est) / w.sum()) ** 2))


def permutation_calibration(groups: dict, fit, shuffle, n_perm: int, seed: int = 7) -> pd.DataFrame:
    """Shuffle the weather across each group's games; compare Q with the shuffled Qs.

    groups: {(pitch, pitcher, season): DataFrame}. fit(df) -> (estimate, se) on a scale
    where the shuffled truth is zero. Returns per pitch type: observed Q, mean shuffled
    Q, permutation p-value and the factor by which to inflate standard errors.
    """
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame([(k[0], *fit(s)) for k, s in groups.items()], columns=["pitch", "est", "se"])
    q_obs = {p: cochran_q(s["est"], s["se"]) for p, s in obs.groupby("pitch")}
    null = {p: [] for p in q_obs}
    for _ in range(n_perm):
        sh = pd.DataFrame([(k[0], *fit(shuffle(s, rng))) for k, s in groups.items()],
                          columns=["pitch", "est", "se"])
        for p, s in sh.groupby("pitch"):
            null[p].append(cochran_q(s["est"], s["se"]))
    rows = []
    for p, q in q_obs.items():
        df = int((obs["pitch"] == p).sum()) - 1
        qn = np.asarray(null[p])
        rows.append({"pitch": p, "Q": q, "Q_shuffled": qn.mean(),
                     "p_perm": (1 + np.sum(qn >= q)) / (1 + n_perm),
                     "se_inflation": max(1.0, np.sqrt(qn.mean() / df)) if df > 0 else 1.0})
    return pd.DataFrame(rows)


def relief_pitches(p: pd.DataFrame) -> pd.DataFrame:
    """Relief appearances by pitchers who pitched in relief in >= 80% of their games."""
    p = p.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    starter = p.groupby("game_pk")["pitcher"].first()
    p = p.assign(relief=p["pitcher"] != p["game_pk"].map(starter))
    share = p.groupby(["pitcher", "game_pk"])["relief"].first().groupby("pitcher").mean()
    return p[p["relief"] & p["pitcher"].map(share >= RELIEF_SHARE)]


def coors_groups(d: pd.DataFrame) -> dict:
    """Spin/velo-adjusted movement, split by pitch type, reliever and season."""
    group = {t: name for name, types in PITCH_GROUPS for t in types}
    d = d.assign(pitch=d["pitch_type"].map(group), coors_i=d["coors"].astype(float))
    d = d[d["pitch"].notna()]
    out = {}
    for pitch, g in d.groupby("pitch"):
        b = clustered_ols(g[~g["coors"]], ["density_pct", "spin_dev", "velo_dev"])["coef"]
        g = g.assign(adj=g["move_pct"] - b["spin_dev"] * g["spin_dev"]
                     - b["velo_dev"] * g["velo_dev"])
        for (pid, season), s in g.groupby(["pitcher", "season"]):
            if (s.loc[s["coors"], "game_pk"].nunique() >= MIN_GAMES
                    and s.loc[~s["coors"], "game_pk"].nunique() >= MIN_GAMES):
                out[(pitch, pid, season)] = s
    return out


def coors_gap(s: pd.DataFrame) -> tuple[float, float]:
    fit = clustered_ols(s, ["coors_i"], y_col="adj")
    return fit["coef"]["coors_i"], fit["se"]["coors_i"]


def shuffle_coors(s: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    flag = s.groupby("game_pk")["coors_i"].first()
    return s.assign(coors_i=s["game_pk"].map(dict(zip(flag.index, rng.permutation(flag.values),
                                                       strict=True))))


def by_season(groups: dict, inflation: dict) -> pd.DataFrame:
    rows = []
    for (pitch, pid, season), s in groups.items():
        gap, gap_se = coors_gap(s)
        gap_se *= inflation.get(pitch, 1.0)
        home, road = s[s["coors"]], s[~s["coors"]]
        dens_gap = home["density_pct"].mean() - road["density_pct"].mean()
        rows.append({"pitch": pitch, "pitcher": pid, "name": s["player_name"].iloc[0],
                     "season": season, "games_coors": home["game_pk"].nunique(),
                     "games_road": road["game_pk"].nunique(), "move_gap": gap,
                     "move_gap_se": gap_se, "density_gap": dens_gap,
                     "sens": gap / dens_gap, "sens_se": gap_se / abs(dens_gap)})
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
                    "between_sd": np.sqrt(tau2)})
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
    ap.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p, games = cc.load(args.data)
    d = cc.vs_road_baseline(cc.add_density(relief_pitches(p), games, args.data))
    groups = coors_groups(d)
    perm = permutation_calibration(groups, coors_gap, shuffle_coors, args.permutations)
    ps = by_season(groups, dict(zip(perm["pitch"], perm["se_inflation"], strict=True)))
    pp, het = combine_and_shrink(ps)
    het = het.merge(perm, on="pitch")
    ps.to_csv(args.out / "reliever_sensitivity_by_season.csv", index=False)
    pp.to_csv(args.out / "reliever_sensitivity.csv", index=False)
    het.to_csv(args.out / "reliever_heterogeneity.csv", index=False)

    print(f"{ps['pitcher'].nunique()} relievers, {len(pp)} reliever-pitch combinations")
    print("\nDo relievers differ? (per pitch type; p_perm from shuffled Coors labels)")
    print(het.round(2).to_string(index=False))
    pairs = stability(ps)
    fastballs = pairs[pairs["pitch"].isin(["Four-seam", "Sinker"])]
    for label, sub in [("all pitch types", pairs), ("four-seams and sinkers", fastballs)]:
        r, pv = stats.pearsonr(sub["dev"], sub["dev_next"])
        print(f"Season-to-season repeat, {label}: r = {r:.2f}, p = {pv:.3f}, {len(sub)} pairs")


if __name__ == "__main__":
    main()
