"""Figures for the free-agent post, as high-resolution PNGs.

Reads the CSVs written by fa_2026_analysis.py and draws:
  fig1_league_air.png    every 2026 pitcher's air, Rockies highlighted, free agents named
  fig2_leavers.png       movement change after leaving the Rockies vs. the air's prediction
  fig3_coors_break.png   four free agents' break away from Coors vs. at Coors
  fig4_home_air.png      average air at each team's home park

The type is Barlow (SIL Open Font License, from Google Fonts). Point --fonts at a
folder with the Barlow and Barlow Condensed .ttf files; without it, matplotlib's
default sans is used.

Usage:
    python scripts/fa_2026_figures.py --out outputs --fonts fonts
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

THIN = "#6A2C91"      # thin air / Coors
DENSE = "#00809A"     # denser air / away from Coors
INK = "#16181D"
MUTED = "#5F6673"
GRID = "#E3E6EA"
GREY = "#BFC4CC"
REF = "#8A909B"
BG = "#FFFFFF"
WIDTH_IN = 8.0
DPI = 220
SOURCE = ("Source: Statcast via Baseball Savant; MLB Stats API game feed; airport weather via "
          "Iowa Environmental Mesonet. Air density from MLB's\ngame-time temperature, park "
          "elevation, and pressure and dew point at the nearest airport. Analysis: pitchwx.")
BODY = "sans-serif"
HEAD = "sans-serif"


def setup_fonts(folder: Path | None) -> None:
    global BODY, HEAD
    if folder and folder.exists():
        for f in folder.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
        names = {f.name for f in font_manager.fontManager.ttflist}
        if "Barlow" in names:
            BODY = "Barlow"
        if "Barlow Condensed" in names:
            HEAD = "Barlow Condensed"
    plt.rcParams.update({
        "font.family": [BODY, "DejaVu Sans"], "font.size": 10.5, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": INK, "axes.linewidth": 0.8, "figure.facecolor": BG,
        "axes.facecolor": BG, "savefig.facecolor": BG,
    })


def frame(fig, title: str, dek: str, source: str = SOURCE) -> None:
    """Accent bar and wordmark, headline, dek (wrapped) and source line, in inches from the top."""
    h = fig.get_figheight()

    def y(inches_from_top: float) -> float:
        return 1 - inches_from_top / h

    fig.patches.append(plt.Rectangle((0.045, y(0.30)), 0.05, 0.045 / h, color=THIN,
                                     transform=fig.transFigure, figure=fig))
    fig.text(0.955, y(0.27), "PITCHWX", family=HEAD, weight="bold", size=10.5, color=THIN,
             ha="right", va="center")
    fig.text(0.045, y(0.40), title, family=HEAD, weight="bold", size=21, va="top")
    fig.text(0.045, y(0.86), textwrap.fill(dek, 108), size=10.5, color=MUTED, va="top",
             linespacing=1.4)
    fig.text(0.045, 0.12 / h, source, size=7.4, color=MUTED, va="bottom", linespacing=1.35)


def clean(ax, left=False, bottom=True) -> None:
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=0)
    if not left:
        ax.set_yticks([])


def pct(v: float, digits: int = 1) -> str:
    """Signed percent with a typographic minus."""
    return f"{v:+.{digits}f}%".replace("-", "\u2212")


def name(last_first: str) -> str:
    last, first = last_first.split(", ")
    return f"{first} {last}"


# --- shared layout --------------------------------------------------------------------------------

def rect(fig, top_in: float, bottom_in: float, left: float = 0.045, right: float = 0.955):
    """Axes rectangle given inches from the top and bottom of the figure."""
    h = fig.get_figheight()
    return [left, bottom_in / h, right - left, 1 - (top_in + bottom_in) / h]


def key(fig, y_in: float, items: list[tuple[str, str]], x0: float = 0.045) -> None:
    """A one-line key under the dek. Each item: (kind, label)."""
    y = 1 - y_in / fig.get_figheight()
    x = x0
    for kind, label in items:
        if kind == "ring":
            fig.lines.append(Line2D([x + 0.008], [y], marker="o", markersize=6.5,
                                    markerfacecolor=BG, markeredgecolor=INK, markeredgewidth=1.2,
                                    transform=fig.transFigure, figure=fig))
            x += 0.022
        elif kind in ("dot-dense", "dot-thin"):
            color = DENSE if kind == "dot-dense" else THIN
            fig.lines.append(Line2D([x + 0.008], [y], marker="o", markersize=7,
                                    markerfacecolor=color, markeredgecolor=color,
                                    transform=fig.transFigure, figure=fig))
            x += 0.022
        elif kind == "arrow":
            fig.patches.append(matplotlib.patches.FancyArrowPatch(
                (x, y), (x + 0.045, y), arrowstyle="-|>,head_length=4,head_width=2.4",
                color=THIN, lw=1.6, transform=fig.transFigure, figure=fig))
            x += 0.053
        elif kind == "tick":
            dy = 0.075 / fig.get_figheight()
            fig.lines.append(Line2D([x + 0.004, x + 0.004], [y - dy, y + dy], color=INK, lw=1.6,
                                    transform=fig.transFigure, figure=fig))
            x += 0.016
        t = fig.text(x, y, label, va="center", size=9.5)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        x = bb.x1 + 0.03


# --- Figure 1 ----------------------------------------------------------------------------------

def swarm(x: np.ndarray, d: float) -> np.ndarray:
    """Beeswarm offsets: place each point at the smallest |y| that doesn't overlap."""
    order = np.argsort(x)
    ys = np.zeros(len(x))
    placed: list[tuple[float, float]] = []
    for i in order:
        near = [(px, py) for px, py in placed if abs(px - x[i]) < d]
        for k in range(0, 400):
            y = (k + 1) // 2 * d * (1 if k % 2 else -1) * 0.87
            if all((px - x[i]) ** 2 + (py - y) ** 2 >= d * d for px, py in near):
                break
        ys[i] = y
        placed.append((x[i], y))
    return ys


def fig1(out: Path) -> None:
    s = pd.read_csv(out / "fig1_league_air.csv")
    screen = pd.read_csv(out / "pitcher_screen_2026.csv")
    s = s.merge(screen[["pitcher", "coors_share", "team"]], on="pitcher")
    s["y"] = swarm(s.air_vs_league.to_numpy(), 0.17)
    fig = plt.figure(figsize=(WIDTH_IN, 5.8), dpi=DPI)
    ax = fig.add_axes(rect(fig, 1.55, 1.0))
    clean(ax)
    within = (s.air_vs_league.abs() <= 3).mean()
    ax.axvspan(-3, 3, color="#F2F3F5", zorder=0, lw=0)
    ax.text(-2.9, 3.75, f"{within:.0%} of pitchers threw within 3%\nof league-average air",
            ha="left", va="top", size=9, color=MUTED, linespacing=1.3)
    ax.plot([0, 0], [-3.4, 2.95], color=REF, lw=0.9, zorder=1)
    other, col = s[~s.pitched_for_col], s[s.pitched_for_col]
    ax.scatter(other.air_vs_league, other.y, s=15, color=GREY, lw=0, zorder=2)
    ax.scatter(col.air_vs_league, col.y, s=22, color=THIN, lw=0, zorder=3)
    fa = s[s.free_agent]
    ax.scatter(fa.air_vs_league, fa.y, s=50, facecolor="none", edgecolor=INK, lw=1.3, zorder=4)
    spots = {  # label centre for each free agent, in data units
        "Sugano, Tomoyuki": (-9.4, -2.5), "Romano, Jordan": (-7.7, 1.6),
        "Quintana, Jose": (-7.2, -1.6), "Lorenzen, Michael": (-4.9, 1.6),
        "Iglesias, Raisel": (-3.5, 2.45), "Ray, Robbie": (3.9, -2.2),
    }
    for r in fa.itertuples():
        ax.annotate(name(r.name), (r.air_vs_league, r.y), spots[r.name], size=9.5,
                    weight="semibold", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=5, shrinkB=4))
    for r in s[(~s.pitched_for_col) & (s.air_vs_league < -4)].itertuples():
        ax.annotate(f"{name(r.name)}, Reds:\n{r.coors_share:.0%} of his pitches at Coors",
                    (r.air_vs_league, r.y), (-5.4, -2.6), size=8.3, color=MUTED, ha="left",
                    va="center", linespacing=1.25,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=2, shrinkB=4))
    ax.text(-10.3, 0.75, f"Rockies pitchers ({len(col)})", color=THIN, size=10,
            weight="semibold", ha="left")
    ax.set_xlim(-11, 5.2)
    ax.set_ylim(-3.4, 3.8)
    ticks = list(range(-10, 6, 2))
    ax.set_xticks(ticks, [pct(t, 0) if t else "League avg." for t in ticks])
    ax.set_xlabel("Average air density in the games he pitched, vs. the 2026 league average  "
                  "(← thinner   denser →)", size=9.5, labelpad=8)
    frame(fig, "Outside Colorado, nearly everyone pitched in normal air",
          f"Each dot is one of the {len(s)} pitchers with 400+ pitches in 2026, placed by the "
          "average air density of the games he pitched in. The six free agents in this piece "
          "are circled.")
    fig.savefig(out / "fig1_league_air.png", dpi=DPI)
    plt.close(fig)


# --- Figure 2 ----------------------------------------------------------------------------------

def fig2(out: Path) -> None:
    f = pd.read_csv(out / "fig2_leavers.csv")
    lv = f[f.direction == "left COL"].sort_values("act").reset_index(drop=True)
    jn = f[f.direction == "joined COL"]
    fig = plt.figure(figsize=(WIDTH_IN, 7.8), dpi=DPI)
    ax = fig.add_axes(rect(fig, 1.9, 1.0, left=0.30))
    clean(ax)
    first = 1.9
    top_y = first + len(lv) - 1
    ax.set_xlim(-16, 24)
    ax.set_ylim(-0.55, top_y + 0.9)
    for x in range(-15, 25, 5):
        ax.axvline(x, color=GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=REF, lw=1.0, zorder=1)

    def row(y, r, color, label):
        ax.plot([r.lo, r.hi], [y, y], color=color, alpha=0.25, lw=6, solid_capstyle="round",
                zorder=2)
        ax.plot([r.pred, r.pred], [y - 0.3, y + 0.3], color=INK, lw=1.7, zorder=3)
        ax.scatter([r.act], [y], s=62, color=color, edgecolor=BG, lw=1.4, zorder=4)
        ax.text(-16.8, y + 0.13, name(r.pitcher), ha="right", va="center", size=10.5,
                weight="semibold")
        ax.text(-16.8, y - 0.27, f"{label}, {r.when}", ha="right", va="center", size=8,
                color=MUTED)

    for i, r in enumerate(lv.itertuples()):
        row(first + i, r, DENSE, f"COL → {r.new_team}")
    for r in jn.itertuples():
        row(0, r, THIN, "LAA → COL")
    ax.text(-16.8, top_y + 0.72, "LEFT COLORADO", ha="right", va="center", size=8.5,
            color=DENSE, weight="bold")
    ax.text(-16.8, 0.72, "JOINED COLORADO", ha="right", va="center", size=8.5, color=THIN,
            weight="bold")
    ax.plot([-41, 24], [1.05, 1.05], color=GRID, lw=0.8, clip_on=False)
    ax.set_xticks(range(-15, 25, 5), [pct(x, 0) if x else "0" for x in range(-15, 25, 5)])
    ax.set_xlabel("Change in pitch movement after the move, with spin and velocity changes "
                  "removed", size=9.5, labelpad=8)
    key(fig, 1.48, [("dot-dense", "Actual change (band: 95% interval)"),
                    ("tick", "Change the air alone predicts")])
    frame(fig, "Every pitcher who left Colorado got his movement back",
          f"The {len(lv)} pitchers who left the Rockies in 2025 or 2026 gained "
          f"{lv.act.mean():.1f}% more movement on average, against {lv.pred.mean():.1f}% "
          "predicted from the change in air. Jordan Romano, who joined Colorado, went the "
          "other way.",
          source=("Source: Statcast via Baseball Savant; MLB Stats API game feed; airport "
                  "weather via Iowa Environmental Mesonet. The prediction uses\nair-density "
                  "rates fitted on 2026 pitchers who never pitched for Colorado. "
                  "Analysis: pitchwx."))
    fig.savefig(out / "fig2_leavers.png", dpi=DPI)
    plt.close(fig)


# --- Figure 3 ----------------------------------------------------------------------------------

PITCH_NAMES = {"CH": "Changeup", "CU": "Curveball", "FC": "Cutter", "FF": "Four-seamer",
               "SI": "Sinker", "SL": "Slider", "ST": "Sweeper", "FS": "Splitter", "SV": "Slurve"}


def fig3(out: Path) -> None:
    f = pd.read_csv(out / "fig3_total_break.csv")
    fig = plt.figure(figsize=(WIDTH_IN, 8.2), dpi=DPI)
    r0 = rect(fig, 1.95, 0.95)
    outer = fig.add_gridspec(1, 2, left=0.16, right=0.955, bottom=r0[1], top=r0[1] + r0[3],
                             wspace=0.52)
    cols = [("Lorenzen, Michael", "Quintana, Jose"), ("Sugano, Tomoyuki", "Romano, Jordan")]
    for c, (upper, lower) in enumerate(cols):
        nu, nl = (f.pitcher == upper).sum(), (f.pitcher == lower).sum()
        spare = max(0, 12 - nu - nl)
        ratios = [nu + 1.3, nl + 2.0] + ([spare] if spare else [])
        sub = outer[0, c].subgridspec(len(ratios), 1, height_ratios=ratios, hspace=0.0)
        for k, who in enumerate((upper, lower)):
            ax = fig.add_subplot(sub[k, 0])
            d = f[f.pitcher == who].sort_values("away").reset_index(drop=True)
            clean(ax, bottom=False)
            ax.set_xlim(0, 21)
            pad_top = 0.95 if k == 0 else 1.3
            ax.set_ylim(-0.6, len(d) - 1 + pad_top + (0.0 if k == 0 else 0.0))
            for x in range(0, 21, 5):
                ax.plot([x, x], [-0.5, len(d) - 0.5], color=GRID, lw=0.7, zorder=0)
            for i, r in enumerate(d.itertuples()):
                ax.annotate("", (r.coors + 0.15, i), (r.away - 0.25, i),
                            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                            color=THIN, lw=1.7, shrinkA=3, shrinkB=0))
                ax.plot([r.pred, r.pred], [i - 0.3, i + 0.3], color=INK, lw=1.7, zorder=3)
                ax.scatter([r.away], [i], s=36, facecolor=BG, edgecolor=INK, lw=1.2, zorder=4)
                ax.text(-0.7, i, PITCH_NAMES.get(r.pitch, r.pitch), ha="right", va="center",
                        size=9.5)
            pos = ax.get_position()
            y_title = pos.y0 + pos.height * (len(d) - 0.35 + 0.6) / (len(d) - 1 + pad_top + 0.6)
            fig.text(pos.x0 - 0.115, y_title, name(who), size=13, family=HEAD, weight="bold",
                     va="bottom")
            fig.text(pos.x1, y_title, f"Coors air {abs(d.air_gap.mean()):.0f}% thinner",
                     size=8.3, color=MUTED, ha="right", va="bottom")
            if k == 1:
                ax.set_xticks(range(0, 21, 5), [f"{x}" for x in range(0, 21, 5)])
                ax.tick_params(axis="x", labelsize=8.5, labelcolor=MUTED, pad=2)
                ax.set_xlabel("Total break, inches", size=9, labelpad=3)
            else:
                ax.set_xticks([])
    key(fig, 1.55, [("ring", "Away from Coors"), ("arrow", "At Coors"),
                    ("tick", "What the thinner air alone predicts at Coors")])
    less = (f.coors < f.away).sum()
    frame(fig, f"At Coors, {less} of their {len(f)} pitch types lost break",
          "Average total break by pitch type, 2026. The pitches lost "
          f"{(f.away - f.coors).mean():.1f} inches at Coors on average, a bit more than the "
          f"{(f.away - f.pred).mean():.1f} inches the thinner air predicts. Romano's slider was "
          "the one pitch that held its break.")
    fig.savefig(out / "fig3_coors_break.png", dpi=DPI)
    plt.close(fig)


# --- Figure 4 ----------------------------------------------------------------------------------

TEAM_NAMES = {"SF": "Giants", "SEA": "Mariners", "BOS": "Red Sox", "NYM": "Mets", "TB": "Rays",
              "MIA": "Marlins", "SD": "Padres", "HOU": "Astros", "TOR": "Blue Jays",
              "NYY": "Yankees", "BAL": "Orioles", "PHI": "Phillies", "WSH": "Nationals",
              "LAA": "Angels", "CHC": "Cubs", "ATH": "Athletics", "CWS": "White Sox",
              "LAD": "Dodgers", "CLE": "Guardians", "DET": "Tigers", "TEX": "Rangers",
              "MIL": "Brewers", "MIN": "Twins", "PIT": "Pirates", "CIN": "Reds",
              "STL": "Cardinals", "KC": "Royals", "AZ": "D-backs", "ATL": "Braves",
              "COL": "Rockies"}


def fig4(out: Path) -> None:
    h = pd.read_csv(out / "fig4_home_air.csv").sort_values("air").reset_index(drop=True)
    fig = plt.figure(figsize=(WIDTH_IN, 8.6), dpi=DPI)
    ax = fig.add_axes(rect(fig, 1.6, 1.0, left=0.25))
    clean(ax)
    lo, hi = -5.2, 5.2
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, len(h) - 0.3)
    for x in range(-4, 6, 2):
        ax.axvline(x, color=GRID, lw=0.7, zorder=0)
    labelled = set(h.index[:4]) | set(h.index[-4:])
    for i, r in enumerate(h.itertuples()):
        cut = r.air < lo + 0.3
        width = lo + 0.3 if cut else r.air
        ax.barh(i, width, height=0.66, color=DENSE if r.air > 0 else THIN, lw=0, zorder=2)
        roof = "" if r.roof_type == "Open" else "*"
        ax.text(lo - 0.15, i, TEAM_NAMES.get(r.home_team, r.home_team) + roof, ha="right",
                va="center", size=10, weight="semibold")
        if cut:
            for dx in (0.55, 0.75):
                ax.plot([width + dx - 0.12, width + dx + 0.12], [i - 0.45, i + 0.45], color=BG,
                        lw=2.2, zorder=3)
            ax.text(width + 1.05, i, f"Coors Field: {pct(r.air)} (bar shortened)", va="center",
                    ha="left", size=8.8, color=BG, weight="semibold", zorder=4)
        elif i in labelled:
            ax.text(r.air + (0.12 if r.air > 0 else -0.12), i, pct(r.air), va="center",
                    ha="left" if r.air > 0 else "right", size=8.5, color=INK)
    ax.axvline(0, color=INK, lw=0.9, zorder=3)
    ax.set_xticks(range(-4, 6, 2), [pct(x, 0) if x else "League avg." for x in range(-4, 6, 2)])
    ax.set_xlabel("Average air density in home games, vs. the 2026 league average", size=9.5,
                  labelpad=8)
    frame(fig, "San Francisco and Seattle had the densest home air in 2026",
          "Dense air adds break to spin-driven pitches and knocks down fly balls; thin air does "
          "the opposite. *Dome or retractable roof: under a closed roof, the indoor temperature "
          "sets the air.")
    fig.savefig(out / "fig4_home_air.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--fonts", type=Path, default=None)
    args = ap.parse_args()
    setup_fonts(args.fonts)
    for draw in (fig1, fig2, fig3, fig4):
        draw(args.out)


if __name__ == "__main__":
    main()
