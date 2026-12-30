"""Figures of the 6-page paper, drawn at their printed size (121 mm text width)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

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
    """Framework figure; units are printed millimetres. Every thumbnail is drawn from the study's own data."""
    sys.path.insert(0, str(ROOT / "code" / "src"))
    import data
    import optimizers as opt
    import grid

    st = json.loads((RESULTS / "statistics.json").read_text())["primary_lgb"]["H1"]
    z = np.load(grid.CACHE / "DE_load_lgb.npz")       # example panels: German load, test year 2019
    val = z["rmse_2019_P2"]
    cube = val.reshape(grid.shape("lgb"))
    W, H = 121, 108
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def panel(x, y, w, h, color, number, title, fill=0.05):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=matplotlib.colors.to_rgba(color, fill), ec=color, lw=0.8))
        ax.add_patch(Circle((x + 2.9, y + h - 2.9), 1.75, fc=color, ec="none"))
        ax.text(x + 2.9, y + h - 2.95, str(number), ha="center", va="center", fontsize=6, color="white",
                fontweight="bold")
        ax.text(x + 5.6, y + h - 2.9, title, ha="left", va="center", fontsize=6.3, fontweight="bold")

    def inset(x, y, w, h):
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.patch.set_alpha(0)
        for side in a.spines.values():
            side.set_visible(False)
        a.set_xticks([])
        a.set_yticks([])
        return a

    def arrow(a, b, color=GREY):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=1.0, color=color,
                                     shrinkA=0, shrinkB=0))

    def text(x, y, s, size=5.6, **kw):
        kw.setdefault("ha", "center")
        ax.text(x, y, s, va="center", fontsize=size, **kw)

    # ---- 1 data: one real week of each series
    panel(0.5, 75, 37, 32.5, GREY, 1, "Grid data (OPSD)")
    start = pd.Timestamp("2019-03-04", tz="UTC")
    for k, (target, color, label) in enumerate((("load", BLUE, "Load"), ("solar", ORANGE, "Solar"),
                                                ("wind", AQUA, "Wind"))):
        week = data.load_series(f"DE_{target}")[0].loc[start:start + pd.Timedelta(hours=167)]
        a = inset(10, 92.3 - 6.3 * k, 26, 5.6)
        a.plot(week.to_numpy(), color=color, lw=0.8)
        a.fill_between(range(len(week)), week.to_numpy(), week.min(), color=color, alpha=0.18, lw=0)
        text(5.4, 95.1 - 6.3 * k, label, color=color, fontweight="bold")
    text(19, 77.6, "DE, FR, GB, ES · 2015–2020 · hourly", 5.4)

    # ---- 2 causal inputs: what is known when day D is forecast
    panel(42, 75, 37, 32.5, GREY, 2, "Day-ahead inputs")
    for k in range(7):
        ax.add_patch(Rectangle((45 + 3.6 * k, 93.5), 3.2, 4.6, fc=matplotlib.colors.to_rgba(BLUE, 0.25 + 0.1 * k),
                               ec="none"))
    ax.add_patch(Rectangle((71, 93.5), 5.5, 4.6, fc="white", ec=VIOLET, lw=1.0, ls="--"))
    text(73.75, 95.8, "D", 6, color=VIOLET, fontweight="bold")
    text(57.4, 99.8, "past days (≤ D−1)", 5.4)
    arrow((60, 93), (60, 90.3))
    for k, line in enumerate(("lags 24–336 h", "daily and weekly statistics", "hour, season, weekday")):
        ax.add_patch(FancyBboxPatch((46, 86.4 - 3.7 * k), 29, 3.1, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="white", ec=GREY, lw=0.5))
        text(60.5, 87.95 - 3.7 * k, line, 5.3)
    text(60.5, 76.7, "16 features, no future values", 5.4)

    # ---- 3 learners: tree ensemble and random-weight network
    panel(83.5, 75, 37, 32.5, GREY, 3, "Two learners")
    for tree in range(3):
        cx, top = 89.5 + 6.2 * tree, 99
        nodes = [(cx, top), (cx - 1.5, top - 3), (cx + 1.5, top - 3), (cx - 2.3, top - 6), (cx - 0.7, top - 6),
                 (cx + 0.7, top - 6), (cx + 2.3, top - 6)]
        for a_, b_ in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
            ax.plot(*zip(nodes[a_], nodes[b_]), color=GREY, lw=0.6)
        for n, (px, py) in enumerate(nodes):
            ax.add_patch(Circle((px, py), 0.6, fc=AQUA if n > 2 else BLUE, ec="none"))
    text(113.5, 96.5, "LightGBM\n640 configs", 5.4, fontweight="bold")
    layers = [(89, [89.5, 87, 84.5, 82]), (96, [90.5, 88, 85.75, 83.5, 81]), (103, [85.75])]
    for (x_a, ys_a), (x_b, ys_b) in zip(layers, layers[1:]):
        for ya in ys_a:
            for yb in ys_b:
                ax.plot([x_a, x_b], [ya, yb], color=GREY, lw=0.3, alpha=0.6)
    for k, (x, ys) in enumerate(layers):
        for y in ys:
            ax.add_patch(Circle((x, y), 0.75, fc=(BLUE, ORANGE, VIOLET)[k], ec="none", zorder=3))
    text(113.5, 85.75, "ELM\n360 configs", 5.4, fontweight="bold")
    text(102, 77.3, "every configuration is trained", 5.4)
    arrow((37.5, 91), (42, 91))
    arrow((79, 91), (83.5, 91))
    arrow((102, 75), (102, 72.3))

    # ---- 4 factor A: validation protocols
    panel(0.5, 38.5, 78.5, 33.5, ORANGE, 4, "Factor A: validation protocol")
    x0, x1, xt = 17, 66, 76.5
    v = x1 - (x1 - x0) / 4

    def bar(a, b, y, color, hatch=None):
        ax.add_patch(Rectangle((a, y), b - a, 3.0, fc=color, ec="white", lw=0.0 if not hatch else 0.2,
                               hatch=hatch))

    for label, y in (("P1 two months", 61.2), ("P2 full year", 56.4), ("P3 rolling ×4", 51.6),
                     ("P4 shuffled", 46.8)):
        text(2.2, y + 1.5, label, 5.5, ha="left")
        bar(x1 + 0.9, xt, y, VIOLET)
    bar(x0, x1 - (x1 - x0) / 24, 61.2, BLUE)
    bar(x1 - (x1 - x0) / 24, x1, 61.2, ORANGE, "////")
    for y in (56.4, 51.6):
        bar(x0, v, y, BLUE)
    bar(v, x1, 56.4, ORANGE, "////")
    for k in range(4):
        q = (x1 - v) / 4
        bar(v + k * q, v + (k + 1) * q - 0.45, 51.6, ORANGE, "////")
    held = np.random.default_rng(2019).random(70) < 0.2
    for k in range(70):
        w_ = (x1 - x0) / 70
        bar(x0 + k * w_, x0 + (k + 1) * w_, 46.8, ORANGE if held[k] else BLUE)
    text((x0 + v) / 2, 66.3, "2015 → Y−2", 5.2, color=GREY)
    text((v + x1) / 2, 66.3, "Y−1", 5.2, color=GREY)
    text((x1 + xt) / 2, 66.3, "test Y", 5.2, color=VIOLET)
    for x, label, color, hatch in ((17, "fit", BLUE, None), (26, "validate", ORANGE, "////"),
                                   (41, "test (after refit on all earlier data)", VIOLET, None)):
        ax.add_patch(Rectangle((x, 41.0), 2.8, 2.2, fc=color, ec="white", lw=0.2, hatch=hatch))
        text(x + 3.6, 42.1, label, 5.3, ha="left")

    # ---- 5 exhaustive error table: the real validation errors, with the choice of each protocol
    panel(83.5, 38.5, 37, 33.5, AQUA, 5, "Error table")
    img = val.reshape(32, 20)
    h = inset(86, 45.2, 32, 20.3)
    h.imshow(img, cmap="Blues_r", aspect="auto", vmax=np.quantile(img, 0.85))
    picks = {p: divmod(int(np.argmin(z[f"rmse_2019_{p}"])), 20) for p in ("P1", "P2", "P3", "P4")}
    done = {}
    for name, (r, c) in picks.items():
        done.setdefault((r, c), []).append(name)
    for (r, c), names in done.items():
        h.plot(c, r, marker="o", ms=4.2, mfc="none", mec=ORANGE, mew=1.1)
        h.annotate(",".join(names), (c, r), xytext=(4 if c < 12 else -4, 4), textcoords="offset points",
                   fontsize=4.8, color=INK, ha="left" if c < 12 else "right", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    text(102, 43.2, "640 configurations (darker = lower error)", 4.9)
    text(102, 40.5, "circles: choice of each protocol", 4.9)
    arrow((79, 55), (83.5, 55))
    ax.plot([92, 92, 20], [38.5, 37.0, 37.0], color=GREY, lw=1.0, solid_capstyle="butt")
    arrow((20, 37.0), (20, 35.5))

    # ---- 6 factor B: real search curves on that table
    panel(0.5, 1, 39.5, 34.5, BLUE, 6, "Factor B: search")
    c = inset(10.5, 12, 27.5, 17.8)
    for name in opt.OPTIMIZERS:
        curves = []
        for seed in range(50):
            order = opt.run(name, cube, 50, seed)
            curves.append(np.minimum.accumulate([cube[i] for i in order])[:50])
        y = 100 * np.mean(curves, axis=0)
        c.plot(np.arange(1, len(y) + 1), y, color=BLUE if name == "RS" else GREY,
               lw=1.3 if name == "RS" else 0.6, zorder=3 if name == "RS" else 2)
    c.set_xlim(1, 50)
    c.set_ylim(100 * cube.min() * 0.995, 100 * np.quantile(cube, 0.3))
    c.spines["left"].set_visible(True)
    c.spines["bottom"].set_visible(True)
    c.set_xticks([1, 25, 50])
    c.tick_params(labelsize=4.8, length=1.5, pad=1)
    c.yaxis.set_major_locator(plt.MaxNLocator(3))
    c.set_yticks(c.get_yticks()[1:-1])
    text(24, 7.6, "configurations tried", 4.9)
    text(3.3, 21, "best val. nRMSE (%)", 4.9, rotation=90)
    text(20.3, 3.9, "random search (blue) and\nTPE, PSO, GA, DE, GWO, WOA", 4.9)

    # ---- 7 selected model on the test year: real forecast against actual
    panel(43, 1, 37, 34.5, VIOLET, 7, "Test forecast")
    hours = z["time_2019"].astype("datetime64[h]")
    first = np.searchsorted(hours, np.datetime64("2019-03-04T00", "h"))
    week = slice(first, first + 168)
    best = int(np.argmin(val))
    f = inset(45.5, 10.5, 32, 17)
    f.plot(z["y_2019"][week] / 1000, color=INK, lw=0.9, label="actual")
    f.plot(z["pred_2019"][best][week] / 1000, color=VIOLET, lw=0.9, ls="--", label="forecast")
    f.legend(fontsize=4.8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.97), handlelength=1.6,
             columnspacing=0.8, borderpad=0)
    text(61.5, 8, "German load, one week of 2019", 4.9)
    text(61.5, 3.8, "selected on validation,\nscored once on test nRMSE", 4.9)

    # ---- 8 outcome
    panel(83.5, 1, 37, 34.5, INK, 8, "What matters more?", fill=0.03)
    r = inset(88, 10.5, 28, 17.5)
    vals = [st["mean_protocol_spread_pct"], st["mean_optimizer_spread_pct"]]
    r.bar([0, 1], vals, width=0.62, color=[ORANGE, BLUE])
    for k, value in enumerate(vals):
        r.text(k, value + 0.06, f"{value:.2f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    r.set_ylim(0, max(vals) * 1.3)
    r.spines["bottom"].set_visible(True)
    r.set_xticks([0, 1], ["validation\nprotocol (A)", "search\nalgorithm (B)"], fontsize=5)
    r.tick_params(length=0, pad=1)
    text(102, 3.4, "LightGBM, spread of test nRMSE, 12 series", 4.9)
    arrow((40, 18), (43, 18))
    arrow((80, 18), (83.5, 18))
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


def evidence() -> Path:
    """(a) protocol against algorithm spread for every series; (b) reserve change by country."""
    st = json.loads((RESULTS / "statistics.json").read_text())["primary_lgb"]["H1"]
    new = pd.read_csv(ROOT / "tables" / "ext_new_by_series.csv")
    new = new[new.learner == "lgb"]
    res = pd.read_csv(ROOT / "tables" / "ext_reserve.csv")
    wide = res.pivot_table(index=["set", "country"], columns="strategy", values="total_pct")
    d = 100 * (wide["P1 best"] / wide["P2 best"] - 1)
    order = list(d.loc["new"].sort_values().index) + list(d.loc["original"].sort_values().index)
    values = d.droplevel("set").loc[order]

    fig, (a, b) = plt.subplots(1, 2, figsize=(121 / 25.4, 46 / 25.4), layout="constrained",
                               width_ratios=[1, 1.3])
    ox = np.array([st["optimizer_spread_pct"][t] for t in st["protocol_spread_pct"]])
    oy = np.array(list(st["protocol_spread_pct"].values()))
    top = 1.15 * max(oy.max(), ox.max(), new.protocol_spread_pct.max(), new.optimizer_spread_pct.max())
    low = 0.8 * min(oy.min(), ox.min(), new.protocol_spread_pct.min(), new.optimizer_spread_pct.min())
    a.plot([low, top], [low, top], color=GREY, lw=0.7, ls="--")
    a.fill_between([low, top], [low, top], top, color=BLUE, alpha=0.06, lw=0)
    a.scatter(ox, oy, s=13, color=BLUE, label="12 original series", zorder=3)
    a.scatter(new.optimizer_spread_pct, new.protocol_spread_pct, s=13, marker="s", facecolor="none",
              edgecolor=ORANGE, lw=0.9, label="24 new series", zorder=3)
    a.set_xscale("log")
    a.set_yscale("log")
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlim(low, top)
    a.set_ylim(low, top)
    a.set_xlabel("spread across search algorithms (%)")
    a.set_ylabel("spread across protocols (%)")
    a.text(0.04, 0.96, "protocol matters more", transform=a.transAxes, va="top", fontsize=6, color=BLUE)
    a.legend(fontsize=5.8, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    a.set_title("(a)", loc="left", fontsize=7, fontweight="bold")

    n_new = len(d.loc["new"])
    x = np.arange(len(values)) + np.r_[np.zeros(n_new), np.full(len(values) - n_new, 0.6)]
    b.bar(x, values.to_numpy(), 0.7, color=[ORANGE if v > 0 else BLUE for v in values])
    b.axhline(0, color=INK, lw=0.6)
    b.set_xticks(x, order, fontsize=5.8)
    b.tick_params(axis="x", length=0)
    b.set_ylabel("reserve change, P1 vs P2 (%)")
    lo, hi = min(values.min(), 0), max(values.max(), 0)
    pad = 0.18 * (hi - lo)
    b.set_ylim(lo - 0.3 * pad, hi + pad)
    b.text(x[:n_new].mean(), hi + 0.55 * pad, "new countries", ha="center", fontsize=6)
    b.text(x[n_new:].mean(), hi + 0.55 * pad, "original", ha="center", fontsize=6)
    b.set_title("(b)", loc="left", fontsize=7, fontweight="bold")
    return save(fig, "evidence")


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
