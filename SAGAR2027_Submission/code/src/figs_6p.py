"""Figures of the 6-page paper, drawn at their printed size (121 mm text width)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, VIOLET, AQUA, INK, GREY = "#257de0", "#f47230", "#6a4ce2", "#00a383", "#191919", "#666666"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "legend.frameon": False, "savefig.dpi": 400, "hatch.linewidth": 0.5})


def save(fig, name, **kw) -> Path:
    FIGS.mkdir(exist_ok=True)
    path = FIGS / f"lncs_{name}.png"
    fig.savefig(path, **kw)
    plt.close(fig)
    return path


def architecture() -> Path:
    """Pipeline of the study; units are millimetres of the printed figure."""
    W, H = 121, 74
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, color, title, lines=(), fill=0.09):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=matplotlib.colors.to_rgba(color, fill), ec=color, lw=0.9))
        ax.text(x + w / 2, y + h - 2.7, title, ha="center", va="center", fontsize=6.8, fontweight="bold")
        for k, line in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.4 - 3.0 * k, line, ha="center", va="center", fontsize=6.1)

    def arrow(a, b, color=GREY):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color,
                                     shrinkA=0, shrinkB=0))

    # row 1: data -> inputs -> exhaustive training
    y1, h1 = 57, 16
    box(0.5, y1, 36, h1, GREY, "Hourly series (OPSD)", ["DE, FR, GB, ES", "load, solar, wind", "12 series"])
    box(42.5, y1, 36, h1, GREY, "Day-ahead inputs", ["16 features from", "days up to D−1", "no future values"])
    box(84.5, y1, 36, h1, AQUA, "Exhaustive training", ["every configuration", "LightGBM: 640", "ELM: 360"])
    arrow((36.5, y1 + h1 / 2), (42.5, y1 + h1 / 2))
    arrow((78.5, y1 + h1 / 2), (84.5, y1 + h1 / 2))
    arrow((102.5, y1), (102.5, 53.5))

    # factor A: the four validation protocols as timelines
    ax.add_patch(FancyBboxPatch((0.5, 23.5), 120, 30, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=matplotlib.colors.to_rgba(ORANGE, 0.05), ec=ORANGE, lw=0.9))
    ax.text(3, 50.6, "Factor A: validation protocol (scores each configuration)", fontsize=6.8,
            fontweight="bold", va="center")
    x0, x1, xt = 30, 99, 117            # history 2015 .. end of Y-1, then test year Y
    year = (x1 - x0) / 4                # four years of history before Y
    v = x1 - year                       # start of the validation year Y-1

    def bar(a, b, y, color, hatch=None):
        ax.add_patch(Rectangle((a, y), b - a, 2.6, fc=color, ec="white", lw=0.0 if not hatch else 0.2,
                               hatch=hatch))

    rows = [("P1  2-month hold-out", 44.4), ("P2  full-year hold-out", 40.2),
            ("P3  rolling origin (×4)", 36.0), ("P4  shuffled days", 31.8)]
    for label, y in rows:
        ax.text(3, y + 1.3, label, va="center", fontsize=6.3)
        bar(x1 + 1.2, xt, y, VIOLET)
    bar(x0, x1 - year / 6, 44.4, BLUE)
    bar(x1 - year / 6, x1, 44.4, ORANGE, "////")
    bar(x0, v, 40.2, BLUE)
    bar(v, x1, 40.2, ORANGE, "////")
    bar(x0, v, 36.0, BLUE)
    for k in range(4):                  # four validated quarters, each fitted on all data before it
        bar(v + k * year / 4, v + (k + 1) * year / 4 - 0.5, 36.0, ORANGE, "////")
    held = np.random.default_rng(2019).random(92) < 0.2
    for k in range(92):
        a = x0 + k * (x1 - x0) / 92
        bar(a, a + (x1 - x0) / 92, 31.8, ORANGE if held[k] else BLUE)
    for x, label, color, hatch in ((30, "fit", BLUE, None), (41, "validate", ORANGE, "////"),
                                   (58, "test year Y, after refit on all earlier data", VIOLET, None)):
        ax.add_patch(Rectangle((x, 26.0), 3.2, 2.2, fc=color, ec="white", lw=0.2, hatch=hatch))
        ax.text(x + 4.2, 27.1, label, va="center", fontsize=6.1)
    arrow((60.5, 23.5), (60.5, 19.5))

    # row 3: factor B -> selection -> outcome
    y3, h3 = 0.5, 19
    box(0.5, y3, 46, h3, BLUE, "Factor B: search algorithm",
        ["random search, TPE, PSO,", "GA, DE, GWO, WOA", "20 / 50 / 100 configurations", "50 seeds each"])
    box(52.5, y3, 30, h3, GREY, "Selected model",
        ["best on validation,", "refitted on all", "data before Y"])
    box(88.5, y3, 32, h3, VIOLET, "Test error (nRMSE)",
        ["spread across A", "against", "spread across B"])
    arrow((46.5, y3 + h3 / 2), (52.5, y3 + h3 / 2))
    arrow((82.5, y3 + h3 / 2), (88.5, y3 + h3 / 2))
    return save(fig, "architecture")


def spreads() -> Path:
    """Per series: spread across protocols against spread across algorithms (LightGBM, primary)."""
    h = json.loads((RESULTS / "statistics.json").read_text())["primary_lgb"]["H1"]
    tasks = list(h["protocol_spread_pct"])
    order = [f"{c}_{t}" for t in ("load", "solar", "wind") for c in ("DE", "FR", "GB", "ES")]
    assert sorted(order) == sorted(tasks)
    a = [h["protocol_spread_pct"][t] for t in order]
    b = [h["optimizer_spread_pct"][t] for t in order]
    x = np.arange(12) + np.repeat([0, 0.7, 1.4], 4)
    fig, ax = plt.subplots(figsize=(121 / 25.4, 34 / 25.4), layout="constrained")
    ax.bar(x - 0.2, a, 0.38, color=BLUE, label="across 4 validation protocols")
    ax.bar(x + 0.2, b, 0.38, color=ORANGE, hatch="////", edgecolor="white", lw=0, label="across 7 search algorithms")
    ax.set_xticks(x, [t.split("_")[0] for t in order])
    ax.tick_params(length=0)
    ax.set_ylabel("spread of test nRMSE (%)")
    for i, name in enumerate(("Load", "Solar", "Wind")):
        ax.text(x[4 * i:4 * i + 4].mean(), max(a + b) * 0.97, name, ha="center", fontsize=7, fontweight="bold")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.6)
    return save(fig, "spreads")


def windows() -> Path:
    w = pd.read_csv(RESULTS / "windows.csv")
    w = w[w.year == 2019]
    fig, axes = plt.subplots(1, 2, figsize=(121 / 25.4, 33 / 25.4), layout="constrained")
    for learner, col, mk, ls, name in (("lgb", BLUE, "o", "-", "LightGBM"), ("elm", ORANGE, "s", "--", "ELM")):
        g = w[w.learner == learner]
        by_len = g.groupby(["task", "months"]).penalty_pct.mean().unstack()
        axes[0].plot([2, 3, 6, 12], [by_len[m].mean() for m in (2, 3, 6, 12)], color=col, marker=mk,
                     ls=ls, lw=1.4, ms=3.5, label=name)
        by_start = g[g.months == 2].groupby("start").penalty_pct.mean()
        axes[1].plot(by_start.index, by_start.values, color=col, marker=mk, ls=ls, lw=1.4, ms=3.5)
    axes[0].set_xticks([2, 3, 6, 12])
    axes[0].set_xlabel("window length (months)")
    axes[0].set_ylabel("extra test error (%)")
    axes[0].set_ylim(bottom=-0.15)
    axes[0].legend(fontsize=6.6)
    axes[1].set_xticks(range(1, 13, 2), ["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
    axes[1].set_xlabel("first month of a 2-month window")
    axes[1].axhline(0, color=GREY, lw=0.6)
    return save(fig, "windows")


if __name__ == "__main__":
    print(architecture(), spreads(), windows(), sep="\n")
