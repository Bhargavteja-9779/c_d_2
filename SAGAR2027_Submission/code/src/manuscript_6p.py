"""Six-page manuscript of the main study in the conference template. Numbers come from result files."""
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
import lncs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGS, TABLES, MS = ROOT / "results", ROOT / "figures", ROOT / "tables", ROOT / "manuscript"
BLUE, ORANGE, VIOLET, INK, GREY = "#257de0", "#f47230", "#6a4ce2", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "hatch.linewidth": 0.5})

pct = lambda x, d=2: f"{x:.{d}f}%"
pv = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
pc = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"


def fig_protocols() -> Path:
    fig, ax = plt.subplots(figsize=(4.7, 1.55))
    rows = [("P1 recent hold-out", (2015, 2018 + 10 / 12), (2018 + 10 / 12, 2019)),
            ("P2 full-year hold-out", (2015, 2018), (2018, 2019))]
    rows += [(f"P3 origin {k + 1}", (2015, 2018 + k / 4), (2018 + k / 4, 2018.25 + k / 4)) for k in range(4)]
    for i, (_, fit, val) in enumerate(rows):
        ax.barh(i, fit[1] - fit[0], left=fit[0], height=0.65, color=BLUE)
        ax.barh(i, val[1] - val[0], left=val[0], height=0.65, color=ORANGE, hatch="////", ec="white", lw=0)
    held = np.random.default_rng(2019).random(160) < 0.2
    for k in range(160):
        ax.barh(6, 4 / 160, left=2015 + k / 40, height=0.65, color=ORANGE if held[k] else BLUE, lw=0)
    for i in range(7):
        ax.barh(i, 1, left=2019.03, height=0.65, color=VIOLET)
    ax.set_yticks(range(7), [r[0] for r in rows] + ["P4 shuffled days"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xticks(range(2015, 2021))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                       plt.Rectangle((0, 0), 1, 1, fc=ORANGE, hatch="////", ec="white"),
                       plt.Rectangle((0, 0), 1, 1, color=VIOLET)],
              labels=["fit", "validate", "test (after refit)"], ncol=3, loc="lower center",
              bbox_to_anchor=(0.45, 0.98), fontsize=7)
    path = FIGS / "lncs_protocols.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_windows() -> Path:
    w = pd.read_csv(RESULTS / "windows.csv")
    w = w[w.year == 2019]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.85))
    for learner, col, mk, ls, name in (("lgb", BLUE, "o", "-", "LightGBM"), ("elm", ORANGE, "s", "--", "ELM")):
        g = w[w.learner == learner]
        by_len = g.groupby(["task", "months"]).penalty_pct.mean().unstack()
        axes[0].plot([2, 3, 6, 12], [by_len[m].mean() for m in (2, 3, 6, 12)], color=col, marker=mk,
                     ls=ls, lw=1.6, ms=4, label=name)
        by_start = g[g.months == 2].groupby("start").penalty_pct.mean()
        axes[1].plot(by_start.index, by_start.values, color=col, marker=mk, ls=ls, lw=1.6, ms=4)
    axes[0].set_xticks([2, 3, 6, 12])
    axes[0].set_xlabel("window length (months)")
    axes[0].set_ylabel("extra test error (%)")
    axes[0].set_ylim(bottom=-0.15)
    axes[0].legend(fontsize=7)
    axes[1].set_xticks(range(1, 13, 2), ["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
    axes[1].set_xlabel("first month of a 2-month window")
    axes[1].axhline(0, color=GREY, lw=0.6)
    fig.tight_layout()
    path = FIGS / "lncs_windows.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    st = json.loads((RESULTS / "statistics.json").read_text())
    w = json.loads((RESULTS / "windows.json").read_text())
    rc = json.loads((RESULTS / "review_checks.json").read_text())
    tm = json.loads((RESULTS / "timing.json").read_text())
    P, E = st["primary_lgb"], st["replication_elm"]
    H1, H2, H3, PR = P["H1"], P["H2"], P["H3"], P["protocols_vs_P2"]
    R, Re = st["robustness"]["lgb"], st["robustness"]["elm"]
    ex, V = st["exhaustive"]["lgb"], st["variance_shares"]["lgb_primary"]
    gains = [-v["mean"] for v in H2.values()]
    ens = ex["ensemble"]["P2"]
    b20 = st["budget20_lgb"]["H2"]["TPE"]
    under_algo = rc["lgb"]["protocol_spread_under_each_algorithm"].values()
    under_proto = rc["lgb"]["optimizer_spread_under_each_protocol"].values()
    lw = w["lgb_2019"]["mean_penalty_by_months"]

    doc = lncs.Paper("Optimiser or Validation Window?")
    doc.front(
        "Optimiser or Validation Window? Hyperparameter Tuning for Day-Ahead Load, Solar and Wind Forecasting",
        "Metaheuristic hyperparameter tuning is common in energy forecasting, but the validation data that "
        "steer the search receive less attention. We compare both on day-ahead load, solar and wind series of "
        "four European countries. Every configuration of a gradient-boosted tree model and an extreme learning "
        "machine (ELM) was trained under four validation protocols, and random search, a tree-structured Parzen "
        "estimator and five metaheuristics were replayed on the same error tables with 50 seeds. For the tree "
        f"model, test error varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and "
        f"{pct(H1['mean_optimizer_spread_pct'])} across algorithms (12 series, {pv(H1['test']['p'])}). The "
        f"difference came from a two-month hold-out, which raised error by {pct(PR['P1']['mean'])} against a "
        "full-year hold-out. No algorithm significantly beat random search at 50 evaluations. The ELM did not "
        "show the same ordering. For boosted trees, validating on a full year is a more useful default than a "
        "more elaborate optimiser.",
        "Hyperparameter optimisation, Metaheuristics, Time-series validation, Load forecasting, "
        "Renewable energy forecasting.")

    doc.h1("Introduction")
    doc.p("Short-term forecasts of electricity demand and of solar and wind generation support unit "
          "commitment, reserve sizing and market bidding [@hong2016]. Forecasting models have hyperparameters, "
          "and tuning them with metaheuristics is common [@mumtahina2024]. A tuning run has two parts: a "
          "*search algorithm* that proposes configurations and a *validation protocol* that scores them on "
          "held-out data. Comparisons usually vary the first, although for time series the hold-out design is "
          "known to affect performance estimates [@tashman2000; @bergmeir2012; @cerqueira2020]. We ask which "
          "of the two matters more for out-of-sample error.")
    doc.p("A recent benchmark compared seven optimisers for one-hour-ahead solar irradiance forecasting at one "
          "site and found small or no differences [@perez2026]. Here (i) the validation protocol is an "
          "experimental factor compared directly with the algorithm, (ii) every configuration is evaluated, so "
          "that searches are replayed against complete error tables as in tabular benchmarks [@klein2019], and "
          "(iii) load, solar and wind are covered for four countries. Random search is a strong baseline "
          "[@bergstra2012], several metaphor-based optimisers have been criticised for weak novelty "
          "[@sorensen2015], and selection on finite validation data can over-fit [@cawley2010; @schneider2025]. "
          "No new optimiser is proposed.")

    doc.h1("Data and Method")
    doc.h2("Data and Forecasting Task")
    doc.p("We use hourly load, solar and onshore wind generation from Open Power System Data, release "
          "2020-10-06 [@opsd2020; @wiese2019], for Germany (DE), France (FR), Great Britain (GB) and Spain "
          "(ES), January 2015 to September 2020: the four largest-load countries with all three series and under "
          "1% missing values. All hours of day *D* are forecast at the end of day *D*−1 from 16 inputs: lagged "
          "values (24 to 336 h), statistics of earlier days and calendar terms. No weather forecasts are used. "
          "Test years 2018 and 2019 are primary and January to September 2020 is a stress set. The score is the "
          "root-mean-square error divided by the series mean before the test year (nRMSE).")
    doc.h2("Validation Protocols")
    doc.p("For test year *Y*, all protocols use only earlier data (Fig. 1). P1 validates on November and "
          "December of year *Y*−1; P2 on the whole of *Y*−1; P3 on four quarterly rolling origins in *Y*−1; P4 "
          "on a random 20% of earlier days, which leaks temporal context. The chosen configuration is refitted "
          "on all data before *Y* and scored once on *Y*.")
    doc.figure(fig_protocols(), "Data used for fitting, validation and testing by each protocol (test year "
               "2019). P4 is drawn schematically.", 104)
    doc.h2("Learners and Search Algorithms")
    doc.p("LightGBM [@ke2017] has a grid of 640 configurations: learning rate {0.02, 0.05, 0.1, 0.2}, leaves "
          "{7, 15, 31, 63}, minimum leaf samples {5, 20, 80, 320}, feature fraction {0.6, 1} and rounds {25, "
          "50, 100, 200, 400}. The ELM [@huang2006] has 360: hidden units {50–800}, eight input scales and nine "
          "ridge penalties. Every configuration is trained under every protocol. Random search, TPE "
          "[@bergstra2011; @akiba2019], PSO [@kennedy1995], GA [@holland1992], DE [@storn1997], GWO "
          "[@mirjalili2014] and WOA [@mirjalili2016], with standard control parameters, are then replayed on "
          "the tables with 50 seeds and budgets of 20, 50 and 100 distinct configurations. Population methods "
          "(10 individuals) are restarted when they stall, so that all use the full budget.")
    doc.h2("Hypotheses and Statistics")
    doc.p("Written before training: **H1**, the spread (maximum minus minimum) of test error across protocols "
          "(random search) exceeds that across algorithms (protocol P2); **H2**, no algorithm beats random "
          "search; **H3**, gains over random search are smaller on test than on validation data. The primary "
          "setting is LightGBM with 50 evaluations. The unit is the series (*n* = 12), averaged over seeds and "
          "years; tests are two-sided Wilcoxon signed-rank [@wilcoxon1945] with Holm correction. The restart "
          "rule was added before any result. After the first run, standardised inputs were clipped to ±5 for "
          "the ELM and reference models, which had failed on non-zero night values in French solar data; "
          "LightGBM was unaffected. The window-length test below is exploratory.")

    doc.h1("Results")
    doc.h2("Accuracy")
    acc = pd.read_csv(TABLES / "short_accuracy.csv", dtype=str)
    keep = ["Persistence (168 h)", "Ridge regression", "MLP, tuned", "LightGBM, default", "ELM, tuned (P2)",
            "LightGBM, tuned (P2)"]
    acc = acc.set_index("Model").loc[keep].reset_index()
    doc.p("For load, tuned LightGBM has the lowest error (Table 1). Without weather inputs, ridge regression, a "
          "tuned perceptron (MLP) and the ELM match or beat it for solar and wind, so those series show how "
          "tuning behaves rather than which forecaster is best.")
    doc.table("Test nRMSE (%), mean of 2018 and 2019 over four countries.",
              [list(acc.columns)] + acc.values.tolist(), [52, 18, 18, 18], "lrrr")
    doc.h2("Search Algorithms")
    g = H3
    rows = [["Optimiser", "Test difference (%) [95% CI]", "Holm *p*", "Gain, val. (%)", "Gain, test (%)"]]
    for o, h in H2.items():
        rows.append([o, f"{h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]", pc(h["p_holm"]),
                     f"{g['gain_val_pct'][o]:.2f}", f"{g['gain_test_pct'][o]:.2f}"])
    doc.p("All guided algorithms reached lower validation error than random search. Their mean test advantage "
          f"was {min(gains):.2f}–{max(gains):.2f}%, none significant after Holm correction (Table 2). This is "
          "not equivalence: several unadjusted intervals exclude zero, and at 20 evaluations TPE did beat "
          f"random search ({pct(b20['mean'])}, adjusted {pv(b20['p_holm'])}). The mean validation gain of "
          f"{pct(H3['mean_gain_val_pct'])} fell to {pct(H3['mean_gain_test_pct'])} on test data "
          f"({pv(H3['test']['p'])}), supporting H3, although this shrinkage was not significant at 20 or 100 "
          "evaluations or in 2020.")
    doc.table("LightGBM: algorithms against random search (P2, 50 evaluations). Negative differences favour "
              "the algorithm.", rows, [22, 42, 17, 20, 20], "lrrrr")
    doc.h2("Validation Protocols")
    p1 = PR["P1"]
    doc.p(f"Test error of LightGBM varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and "
          f"{pct(H1['mean_optimizer_spread_pct'])} across algorithms; the protocol spread was larger for "
          f"{H1['test']['n_positive']} of 12 series ({pv(H1['test']['p'])}), supporting H1. The two-month "
          f"hold-out drives this: relative to P2, P1 changed error by {p1['mean']:+.2f}% (Holm "
          f"{pv(p1['p_holm'])}), P3 by {PR['P3']['mean']:+.2f}% ({pv(PR['P3']['p_holm'])}) and P4 by "
          f"{PR['P4']['mean']:+.2f}% ({pv(PR['P4']['p_holm'])}). Without P1 the protocol spread is "
          f"{pct(R['without_P1']['mean_pct'])}, no larger than the algorithm spread.")
    doc.p("Because P1 is both short and in winter, the full-year models were re-scored on shorter windows of "
          "the same year with the training data unchanged (Fig. 2). In 2019 the LightGBM penalty against 12 "
          f"months was {pct(lw['2'])} for two months, {pct(lw['3'])} for three and {pct(lw['6'])} for six, with "
          "a penalty at all six positions of the two-month window. For LightGBM, window length rather than the "
          "particular season is the main cause.")
    doc.figure(fig_windows(), "Extra test error from a validation window shorter than 12 months, training data "
               "held fixed (test year 2019).", 118)
    doc.h2("Robustness and Limits of the Finding")
    rows = [["Setting", "Protocols (%)", "Algorithms (%)", "Series", "*p*"]]
    for key, label in (("primary_lgb", "LightGBM, primary"), ("budget20_lgb", "LightGBM, 20 evaluations"),
                       ("budget100_lgb", "LightGBM, 100 evaluations"), ("stress2020_lgb", "LightGBM, 2020"),
                       ("replication_elm", "ELM, 2018–2019"), ("stress2020_elm", "ELM, 2020")):
        h = st[key]["H1"]
        rows.append([label, f"{h['mean_protocol_spread_pct']:.2f}", f"{h['mean_optimizer_spread_pct']:.2f}",
                     f"{h['test']['n_positive']}/{h['test']['n']}", pc(h["test"]["p"])])
    doc.p("The ordering held for LightGBM in every setting of Table 3, in all four countries and with any one "
          f"series left out. The protocol spread was {min(under_algo):.2f}–{max(under_algo):.2f}% under each "
          f"algorithm and the algorithm spread {min(under_proto):.2f}–{max(under_proto):.2f}% under each "
          "protocol. The ELM does **not** replicate H1: the algorithm mattered more for load "
          f"({pct(Re['by_target']['load']['optimizer_pct'])} against "
          f"{pct(Re['by_target']['load']['protocol_pct'])}) and the protocol more for solar and wind, with the "
          "mean driven by French solar.")
    doc.table("Mean spread of test nRMSE across protocols and across algorithms; series with the larger "
              "protocol spread.", rows, [46, 22, 24, 15, 14], "lrrrr")
    doc.p(f"The search seed explained {100 * V['seed']:.0f}% of the within-series variance of LightGBM test "
          f"error, the protocol {100 * V['protocol']:.0f}% and the algorithm {100 * V['optimizer']:.1f}%, so "
          "single-run comparisons of optimisers are unreliable. Averaging the ten best random-search "
          f"configurations, a known ensemble method [@caruana2004], lowered error on all 12 series (mean "
          f"{pct(-ens['mean'])}, {pv(ens['p'])}), more than any change of algorithm. The full LightGBM grid "
          f"takes about {tm['lgb']['full_grid_seconds']:.0f} s per split on one CPU thread.")

    doc.h1("Discussion and Conclusion")
    doc.p("For gradient-boosted trees these data suggest: validate on a window that covers a year; average the "
          "best few configurations; only then consider the search algorithm. That a two-month window selects "
          "less reliably than a year is expected in direction; what is measured here is its size relative to "
          "the choice of optimiser. The small optimiser effect agrees with [@perez2026], and the loss of "
          "validation gains on later data is consistent with over-tuning [@schneider2025].")
    doc.p("**Limitations.** No weather forecasts are used. Only two learners and grids of at most five "
          "dimensions were studied; guided search may gain more in large or continuous spaces. Control "
          "parameters of the metaheuristics were not tuned. The 12 series come from four European countries and "
          "are not independent. Inputs assume that all of day *D*−1 is available, which is optimistic. In "
          "conclusion, the validation window mattered more than the search algorithm for boosted trees, mainly "
          "because a two-month hold-out chose worse configurations; the ELM showed no such ordering.")
    doc.small("**Data and code availability.** Data: Open Power System Data [@opsd2020]. Code and results: "
              "[repository link].")
    doc.small("**Acknowledgments.** [Funding source, or delete this paragraph.] An AI assistant (Claude Code, "
              "Anthropic) was used to design and implement the experiments, run the analysis and draft the "
              "manuscript. [Authors: confirm you have checked the work and take responsibility for it.]")
    doc.small("**Disclosure of Interests.** The authors have no competing interests to declare that are "
              "relevant to the content of this article. [Confirm.]")
    doc.references()
    out = MS / "SAGAR2027_Manuscript_template.docx"
    pages = doc.save(out)
    print("written", out, "pages", pages, "references", len(doc.cited))


if __name__ == "__main__":
    main()
