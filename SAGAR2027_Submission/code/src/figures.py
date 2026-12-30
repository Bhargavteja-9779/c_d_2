"""All manuscript figures, drawn only from result files and error tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGS, TABLES = ROOT / "results", ROOT / "figures", ROOT / "tables"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, GREY = "#191919", "#666666"
OPTS = ["TPE", "PSO", "GA", "DE", "GWO", "WOA"]
LABEL = {f"{c}_{t}": f"{c} {t}" for c in data.COUNTRIES for t in data.TARGETS}

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.grid": False, "hatch.linewidth": 0.5})


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(7.0, 1.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    boxes = [("12 series\nload, solar, wind\nDE, FR, GB, ES", 0),
             ("4 validation\nprotocols\nP1, P2, P3, P4", 20.5),
             ("Exhaustive grids\nevery configuration\nLightGBM, ELM", 41),
             ("7 optimisers\nbudgets 20/50/100\n50 seeds", 61.5),
             ("Refit and score\nonce on the\ntest year", 82)]
    for text, x in boxes:
        ax.add_patch(plt.Rectangle((x, 6), 17, 18, fc="#eef4fd", ec=BLUE, lw=0.9))
        ax.text(x + 8.5, 15, text, ha="center", va="center", fontsize=6.6)
    for x in (17, 37.5, 58, 78.5):
        ax.annotate("", xy=(x + 3.5, 15), xytext=(x, 15), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax.text(50, 1.5, "The test year is never used to train, to select or to stop.",
            ha="center", fontsize=7.4, color=GREY)
    save(fig, "fig1_workflow")


def timeline():
    """Which data each protocol fits on and validates on, for test year 2019."""
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    rows = [("P1 recent holdout", [(2015, 2018 + 10 / 12)], [(2018 + 10 / 12, 2019)]),
            ("P2 full-year holdout", [(2015, 2018)], [(2018, 2019)]),
            ("P3 origin 1", [(2015, 2018)], [(2018, 2018.25)]),
            ("P3 origin 2", [(2015, 2018.25)], [(2018.25, 2018.5)]),
            ("P3 origin 3", [(2015, 2018.5)], [(2018.5, 2018.75)]),
            ("P3 origin 4", [(2015, 2018.75)], [(2018.75, 2019)])]
    for i, (name, tr, va) in enumerate(rows):
        for a, b in tr:
            ax.barh(i, b - a, left=a, height=0.6, color=BLUE)
        for a, b in va:
            ax.barh(i, b - a, left=a, height=0.6, color=ORANGE, hatch="////", ec="white", lw=0)
        ax.barh(i, 1, left=2019.03, height=0.6, color=VIOLET)
    rng = np.random.default_rng(2019)
    held = rng.random(160) < 0.2
    for k in range(160):
        ax.barh(6, 4 / 160, left=2015 + k * 4 / 160, height=0.6, color=ORANGE if held[k] else BLUE, lw=0)
    ax.barh(6, 1, left=2019.03, height=0.6, color=VIOLET)
    ax.set_yticks(range(7), [r[0] for r in rows] + ["P4 shuffled days"])
    ax.invert_yaxis()
    ax.set_xticks(range(2015, 2021))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                       plt.Rectangle((0, 0), 1, 1, fc=ORANGE, hatch="////", ec="white"),
                       plt.Rectangle((0, 0), 1, 1, color=VIOLET)],
              labels=["fit", "validate", "test (after refit on all earlier data)"],
              ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7.5)
    save(fig, "fig2_protocols")


def spread(st):
    h = st["primary_lgb"]["H1"]
    e = st["replication_elm"]["H1"]
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
    for ax, d, name in zip(axes, (h, e), ("LightGBM", "ELM")):
        tasks = list(d["protocol_spread_pct"])
        x = np.arange(len(tasks))
        ax.bar(x - 0.2, [d["protocol_spread_pct"][t] for t in tasks], 0.38, color=BLUE,
               label="across 4 validation protocols (random search)")
        ax.bar(x + 0.2, [d["optimizer_spread_pct"][t] for t in tasks], 0.38, color=ORANGE, hatch="////",
               ec="white", lw=0, label="across 7 optimisers (protocol P2)")
        ax.set_ylabel(f"{name}\nspread of test nRMSE (%)")
        ax.set_xticks(x, [LABEL[t] for t in tasks], rotation=40, ha="right")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.2)
    axes[1].set_ylim(0, 10)
    tasks = list(e["protocol_spread_pct"])
    for i, t in enumerate(tasks):
        if e["protocol_spread_pct"][t] > 10:
            axes[1].annotate(f"{e['protocol_spread_pct'][t]:.0f} (cut)", (i - 0.2, 10), ha="right",
                             va="top", fontsize=7, color=INK, xytext=(-5, -1), textcoords="offset points")
    save(fig, "fig3_spread")


def gains(st):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=False)
    for ax, key, name in zip(axes, ("primary_lgb", "replication_elm"), ("LightGBM", "ELM")):
        h = st[key]["H3"]
        x = np.arange(len(OPTS))
        ax.bar(x - 0.2, [h["gain_val_pct"][o] for o in OPTS], 0.38, color=BLUE, label="validation")
        ax.bar(x + 0.2, [h["gain_test_pct"][o] for o in OPTS], 0.38, color=ORANGE, hatch="////",
               ec="white", lw=0, label="test")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(x, OPTS)
        ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("gain over random search (%)")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_gains")


def budget(st):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    for ax, l, name in zip(axes, ("lgb", "elm"), ("LightGBM", "ELM")):
        b = st["budget"][l]
        for c, col, mk, ls, lab in (("val", BLUE, "o", "-", "validation"), ("test", ORANGE, "s", "--", "test")):
            ax.plot([20, 50, 100], [b[f"{c}_{n}"] for n in (20, 50, 100)], color=col, marker=mk,
                    ls=ls, lw=2, ms=6, label=lab)
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xticks([20, 50, 100])
        ax.set_xlabel("distinct configurations evaluated")
        ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("error reduction vs budget 20 (%)")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig5_budget")


def decomposition(st):
    """Gap between the best-on-validation and best-on-test configurations, per protocol."""
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    protos = ["P1", "P2", "P3", "P4"]
    x = np.arange(4)
    for off, l, col, hatch, name in ((-0.2, "lgb", BLUE, None, "LightGBM"), (0.2, "elm", ORANGE, "////", "ELM")):
        vals = [st["exhaustive"][l]["selection_gap_pct"][p] for p in protos]
        ax.bar(x + off, vals, 0.38, color=col, hatch=hatch, ec="white", lw=0, label=name)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=GREY)
    ax.set_xticks(x, ["P1 recent", "P2 full year", "P3 rolling", "P4 shuffled"])
    ax.set_ylabel("selection gap after\nexhaustive search (%)")
    ax.legend(fontsize=7.5)
    save(fig, "fig6_selection_gap")


def windows():
    """Test-error penalty of shorter validation windows, training data held fixed."""
    w = pd.read_csv(RESULTS / "windows.csv")
    w = w[w.year == 2019]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    for l, col, mk, ls, name in (("lgb", BLUE, "o", "-", "LightGBM"), ("elm", ORANGE, "s", "--", "ELM")):
        g = w[w.learner == l]
        by_len = g.groupby(["task", "months"]).penalty_pct.mean().unstack()
        x = [2, 3, 6, 12]
        axes[0].plot(x, [by_len[m].mean() for m in x], color=col, marker=mk, ls=ls, lw=2, ms=6, label=name)
        by_start = g[g.months == 2].groupby("start").penalty_pct.mean()
        axes[1].plot(by_start.index, by_start.values, color=col, marker=mk, ls=ls, lw=2, ms=6, label=name)
    axes[0].set_xticks([2, 3, 6, 12])
    axes[0].set_xlabel("validation window (months)")
    axes[0].set_ylabel("test error above 12-month window (%)")
    axes[1].set_xticks(range(1, 13, 2), ["Jan-Feb", "Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct", "Nov-Dec"],
                       rotation=40, ha="right")
    axes[1].set_xlabel("position of the 2-month window")
    axes[0].set_ylim(bottom=-0.15)
    axes[1].axhline(0, color=GREY, lw=0.6)
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig9_windows")


def scatter():
    """Validation against test error for every configuration; series with median rank agreement."""
    summ = pd.read_csv(RESULTS / "tables_summary.csv")
    g = summ[(summ.learner == "lgb") & (summ.year == 2019) & (summ.protocol == "P2")].sort_values("spearman")
    task = g.task.iloc[len(g) // 2]
    z = np.load(grid.CACHE / f"{task}_lgb.npz")
    test = 100 * z["rmse_2019_test"]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.9), sharey=True)
    for ax, p in zip(axes, ["P1", "P2", "P3", "P4"]):
        val = 100 * z[f"rmse_2019_{p}"]
        best = int(np.argmin(val))
        ax.scatter(val, test, s=4, color=BLUE, alpha=0.35, lw=0)
        ax.scatter(val[best], test[best], marker="*", s=90, color=ORANGE, ec=INK, lw=0.5)
        ax.axhline(test.min(), color=GREY, lw=0.7, ls=":")
        ax.set_title(p, fontsize=9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        lo, hi = val.min(), val.max()
        ax.set_xticks([lo * 1.01, hi * 0.99], [f"{lo:.0f}", f"{hi:.0f}"])
    lo, hi = test.min(), test.max()
    axes[0].set_yticks([lo, hi], [f"{lo:.1f}", f"{hi:.0f}"])
    axes[0].set_ylabel(f"{LABEL[task]} 2019\ntest nRMSE (%)")
    fig.supxlabel("validation nRMSE (%)", fontsize=8.5, y=-0.11)
    save(fig, "fig7_val_test")


def errors():
    """Where the error sits: by month and hour, exhaustive P2 LightGBM choice, 2018-2019."""
    rows = []
    for task in data.TASKS:
        z = np.load(grid.CACHE / f"{task}_lgb.npz")
        tz = data.COUNTRIES[task.split("_")[0]][1]
        for yr in data.PRIMARY_YEARS:
            i = int(np.argmin(z[f"rmse_{yr}_P2"]))
            when = pd.to_datetime(z[f"time_{yr}"].astype("datetime64[h]")).tz_localize("UTC").tz_convert(tz)
            err = z[f"pred_{yr}"][i] - z[f"y_{yr}"]
            rows.append(pd.DataFrame(dict(task=task, target=task.split("_")[1], month=when.month,
                                          hour=when.hour, weekend=when.dayofweek >= 5,
                                          se=(err / float(z[f"level_{yr}"])) ** 2, bias=err / float(z[f"level_{yr}"]))))
    e = pd.concat(rows)
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    styles = {"load": (BLUE, "o", "-"), "solar": (ORANGE, "s", "--"), "wind": (AQUA, "^", "-.")}
    for ax, by in zip(axes, ("month", "hour")):
        m = np.sqrt(e.groupby(["target", "task", by]).se.mean()).groupby(["target", by]).mean() * 100
        out[by] = m.unstack(0).round(3)
        for t, (col, mk, ls) in styles.items():
            ax.plot(m[t].index, m[t].values, color=col, marker=mk, ls=ls, lw=1.8, ms=3.5, label=t)
        ax.set_xlabel(f"{by} (local time)")
        ax.set_xticks(range(1, 13) if by == "month" else range(0, 24, 4))
        ax.set_yscale("log")
        ax.set_yticks([3, 5, 10, 20, 50, 100], ["3", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_ylim(m.min() * 0.85, m.max() * 1.2)
    axes[0].set_ylabel("nRMSE (%), log scale")
    axes[0].legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.16))
    fig.tight_layout()
    save(fig, "fig8_errors")
    for by, t in out.items():
        t.to_csv(TABLES / f"error_by_{by}.csv")
    w = np.sqrt(e.groupby(["target", "task", "weekend"]).se.mean()).groupby(["target", "weekend"]).mean() * 100
    w.unstack(1).to_csv(TABLES / "error_by_weekend.csv")
    (e.groupby(["task"]).bias.mean() * 100).to_csv(TABLES / "bias_by_series.csv")


def main():
    st = json.loads((RESULTS / "statistics.json").read_text())
    workflow()
    timeline()
    spread(st)
    gains(st)
    budget(st)
    decomposition(st)
    windows()
    scatter()
    errors()


if __name__ == "__main__":
    main()
