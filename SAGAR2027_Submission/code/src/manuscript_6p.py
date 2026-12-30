"""Six-page manuscript of the main study in the conference template. Numbers come from result files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import figs_6p as figs  # noqa: E402
import lncs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGS, TABLES, MS = ROOT / "results", ROOT / "figures", ROOT / "tables", ROOT / "manuscript"
pct = lambda x, d=2: f"{x:.{d}f}%"
pv = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
pc = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    st = json.loads((RESULTS / "statistics.json").read_text())
    w = json.loads((RESULTS / "windows.json").read_text())
    rc = json.loads((RESULTS / "review_checks.json").read_text())
    met = json.loads((RESULTS / "metrics.json").read_text())
    X = rc["extra"]
    P, E = st["primary_lgb"], st["replication_elm"]
    H1, H2, H3, PR = P["H1"], P["H2"], P["H3"], P["protocols_vs_P2"]
    R, Re = st["robustness"]["lgb"], st["robustness"]["elm"]
    ex, exe = st["exhaustive"]["lgb"], st["exhaustive"]["elm"]
    V = st["variance_shares"]["lgb_primary"]
    ens, ense = ex["ensemble"]["P2"], exe["ensemble"]["P2"]
    full_grid = ex["exhaustive_vs_rs50"]["P2"]
    b20 = st["budget20_lgb"]["H2"]["TPE"]
    under_algo = rc["lgb"]["protocol_spread_under_each_algorithm"].values()
    under_proto = rc["lgb"]["optimizer_spread_under_each_protocol"].values()
    lw, lw20 = w["lgb_2019"]["mean_penalty_by_months"], w["lgb_2020"]["mean_penalty_by_months"]
    p23 = R["P2_vs_P3_only"]
    g2, g1 = X["gain_over_default_P2"]["mean"], X["gain_over_default_P1"]["mean"]

    # author details stay out of the repository: with data/authors.json the filled copy goes to manuscript/final/
    private = data.ROOT / "data" / "authors.json"
    who = json.loads(private.read_text()) if private.exists() and "--anonymous" not in sys.argv else {}
    doc = lncs.Paper("Optimiser or Validation Window?", who.get("running", "[Author names]"))
    doc.front(
        "Optimiser or Validation Window? Metaheuristic Hyperparameter Tuning for Day-Ahead Load, Solar and "
        "Wind Forecasting",
        "Metaheuristic hyperparameter tuning is common in energy forecasting, but the validation data that "
        "steer the search receive less attention. We compare the two on day-ahead load, solar and onshore wind "
        "forecasting in four European countries (12 series). Every configuration of a gradient-boosted tree "
        "model and of an extreme learning machine (ELM) was trained under four validation protocols, and "
        "random search, a tree-structured Parzen estimator and five metaheuristics were replayed on identical "
        "error tables with 50 seeds. For boosted trees, relative test error varied by "
        f"{pct(H1['mean_protocol_spread_pct'])} across protocols and {pct(H1['mean_optimizer_spread_pct'])} "
        f"across algorithms ({pv(H1['test']['p'])}). The gap came from a two-month hold-out, which was worse "
        f"than a full-year hold-out in all {X['series_P1_worse_than_P2']} series (mean {pct(PR['P1']['mean'])}); "
        "without it the two spreads were similar. No algorithm significantly beat random search at 50 "
        "evaluations. For the ELM the difference between the two factors was not significant. For day-ahead "
        "boosted-tree forecasters, covering a full year in validation matters more than choosing a more "
        "elaborate optimiser.",
        "Hyperparameter optimisation, Metaheuristics, Time-series validation, Load forecasting, "
        "Renewable energy forecasting.",
        **{k: who[k] for k in ("authors", "addresses") if k in who})

    doc.h1("Introduction")
    doc.p("Short-term forecasts of electricity demand and of solar and wind generation support unit "
          "commitment, reserve sizing and market bidding [@hong2016]. Forecasting models have hyperparameters, "
          "and tuning them with metaheuristics is common [@mumtahina2024]. A tuning run has two parts: a "
          "*search algorithm* that proposes configurations and a *validation protocol* that scores them on "
          "held-out data. Comparisons usually vary the first, although for time series the hold-out design is "
          "known to affect performance estimates [@tashman2000; @bergmeir2012]. An operator who "
          "retrains forecasters needs to know which of the two deserves the effort.")
    doc.p("A recent benchmark compared seven optimisers for one-hour-ahead solar irradiance forecasting at one "
          "site and found small or no differences [@perez2026]. Random search is a strong baseline "
          "[@bergstra2012], metaphor-based optimisers are often criticised [@sorensen2015], and selection on "
          "finite validation data can over-fit [@schneider2025]. We propose no new optimiser. We contribute a "
          "controlled comparison in which validation protocol and search algorithm are crossed, every "
          "configuration is evaluated so that all algorithms read identical error tables, and window length is "
          "separated from the loss of recent training data.")

    doc.h1("Data and Method")
    doc.p("Figure 1 summarises the study: two factors, the validation protocol (A) and the search algorithm "
          "(B), are crossed on the same series, hyperparameter grids and test years.")
    doc.figure(figs.architecture(), "Study design. Every configuration is trained once per protocol, so that "
               "all search algorithms read the same error tables. P4 is drawn schematically.", 108)
    doc.h2("Data, Inputs and Validation Protocols")
    doc.p("Hourly load, solar and onshore wind generation come from Open Power System Data, release 2020-10-06 "
          "[@opsd2020; @wiese2019], January 2015 to September 2020, for the four largest-load countries with all "
          "three series and under 1% missing values. All hours of UTC day *D* are forecast at the end of day "
          "*D*−1 from lags of 24, 48, 72, 168 and 336 h; previous-day mean, minimum and maximum; previous-week "
          "mean; seven-day mean of the same hour; sine and cosine of hour and day of year; weekday; and a "
          "weekend flag. Input gaps are filled from the same hour of an earlier day. No weather forecasts are "
          "used. Test years *Y* = 2018 and 2019 are primary and January to September 2020 is a stress set. The "
          "score is the root-mean-square error divided by the series mean before *Y* (nRMSE). **P1** validates "
          "on November and December of *Y*−1; **P2** on all of *Y*−1; **P3** pools four quarterly rolling "
          "origins in *Y*−1; **P4** validates on a random 20% of earlier days, which leaks temporal context. The "
          "chosen configuration is refitted on all data before *Y* and scored once on *Y*.")
    doc.h2("Learners and Search Algorithms")
    doc.p("LightGBM [@ke2017] (squared error on the standardised target, fixed seed) uses learning rate {0.02, "
          "0.05, 0.1, 0.2}, leaves {7, 15, 31, 63}, minimum leaf samples {5, 20, 80, 320}, feature fraction "
          "{0.6, 1} and rounds {25, 50, 100, 200, 400}. The ELM [@huang2006] (tanh units, fixed random weights) "
          "uses 50 to 800 hidden units, eight input scales from 0.03 to 3 and nine ridge penalties from 10^−6^ "
          "to 10^2^. The algorithms are random search, TPE [@bergstra2011] (Optuna [@akiba2019] defaults), PSO "
          "[@kennedy1995] (*w* = 0.729, *c*~1~ = *c*~2~ = 1.494), GA [@holland1992] (crossover 0.9, mutation "
          "1/*d*, one elite), DE [@storn1997] (*F* = 0.5, *CR* = 0.9), GWO [@mirjalili2014] and WOA "
          "[@mirjalili2016] (*b* = 1). Population methods use 10 individuals on rounded grid positions and are "
          "restarted after 100 consecutive revisits, so that all use the full budget of distinct "
          "configurations.")
    doc.h2("Hypotheses and Statistics")
    doc.p("Written before training: **H1**, the spread of test error across protocols (random search) exceeds "
          "that across algorithms (protocol P2); **H2**, no algorithm beats random search; **H3**, gains over "
          "random search are smaller on test than on validation data. A spread is maximum minus minimum, "
          "divided by the random-search P2 value. The primary setting is LightGBM with 50 evaluations. The unit "
          "is the series (*n* = 12), averaged over seeds and years; tests are two-sided Wilcoxon signed-rank "
          "[@wilcoxon1945] with Holm correction. The restart rule was added before any result (without it mean "
          f"LightGBM test error changes by at most {pct(X['no_restart_max_change_pct'])}). After the first run, "
          "inputs were clipped to ±5 standard deviations for the ELM and reference models, which had failed on "
          "French solar data, and the reference perceptron (MLP) was tuned; LightGBM was unaffected.")

    doc.h1("Results")
    doc.h2("Accuracy")
    a = pd.read_csv(TABLES / "accuracy_by_target.csv").set_index(["model", "target"]).rmse
    models = [("persistence", "Persist."), ("ridge", "Ridge"), ("mlp", "MLP"),
              ("lightgbm-default", "LGBM def."), ("ELM-tuned-P2", "ELM"), ("LightGBM-tuned-P2", "LGBM tuned")]
    def value(key, t):
        if key == "persistence":
            return min(a.loc[("persistence-24h", t)], a.loc[("persistence-168h", t)])
        return a.loc[(key, t)]
    rows = [["Series"] + [name for _, name in models]]
    for t in ("load", "solar", "wind"):
        rows.append([t.title()] + [f"{100 * value(k, t):.2f}" for k, _ in models])
    nmae = lambda k: 100 * met[f"{k}|solar"]["nmae"]
    doc.p("Tuned LightGBM has the lowest load error (Table 1). Without weather inputs, ridge regression, the "
          "MLP and the ELM match or beat it in nRMSE for solar and wind, so those series show how tuning "
          f"behaves rather than which forecaster is best; in normalised mean absolute error (nMAE) its solar "
          f"value ({pct(nmae('LightGBM-tuned-P2'))}) is level with 24 h persistence "
          f"({pct(nmae('persistence-24h'))}). Against default settings, tuning with P2 reduced LightGBM nRMSE by "
          f"{pct(g2)} on average, and with P1 by only {pct(g1)}.")
    doc.table("Test nRMSE (%), mean of 2018 and 2019 over four countries. Tuned: random search, 50 "
              "evaluations; persistence: the better of 24 h and 168 h.", rows,
              [19, 17, 15, 15, 20, 15, 20], "lrrrrrr")
    doc.h2("Search Algorithms")
    diffs = ", ".join(f"{o} {h['mean']:+.2f}" for o, h in H2.items())
    doc.p("All guided algorithms reached lower validation error than random search. Their test error relative "
          f"to random search differed by {diffs}% (negative is better); none was significant after Holm "
          f"correction (smallest adjusted {pv(min(h['p_holm'] for h in H2.values()))}). This is not "
          "equivalence: several unadjusted 95% intervals exclude zero, and at 20 evaluations TPE did beat "
          f"random search ({pct(b20['mean'])}, adjusted {pv(b20['p_holm'])}). The mean validation gain of "
          f"{pct(H3['mean_gain_val_pct'])} fell to {pct(H3['mean_gain_test_pct'])} on test data "
          f"({pv(H3['test']['p'])}), supporting H3, though not significantly at 20 or 100 evaluations or in "
          "2020. Even evaluating all 640 configurations instead of 50 random ones lowered test error by only "
          f"{pct(-full_grid['mean'])} ({pv(full_grid['p'])}).")
    doc.h2("Validation Protocols")
    p1 = PR["P1"]
    doc.p(f"Test error of LightGBM varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and "
          f"{pct(H1['mean_optimizer_spread_pct'])} across algorithms (medians {pct(X['median_protocol_spread'])} "
          f"and {pct(X['median_optimizer_spread'])}); the protocol spread was larger for "
          f"{H1['test']['n_positive']} of 12 series ({pv(H1['test']['p'])}), supporting H1. The two-month "
          f"hold-out drives this: relative to P2, P1 changed error by {p1['mean']:+.2f}% (Holm "
          f"{pv(p1['p_holm'])}), P3 by {PR['P3']['mean']:+.2f}% ({pv(PR['P3']['p_holm'])}) and P4 by "
          f"{PR['P4']['mean']:+.2f}% ({pv(PR['P4']['p_holm'])}). Without P1 the protocol spread is "
          f"{pct(R['without_P1']['mean_pct'])}, comparable to the algorithm spread "
          f"({pv(R['without_P1']['test']['p'])}), and between the two full-year temporal protocols, P2 and P3, "
          f"it is only {pct(p23['mean_pct'])}, smaller than the algorithm spread ({pv(p23['test']['p'])}). The "
          f"result also holds for nMAE ({pct(X['nmae']['protocol'])} against {pct(X['nmae']['optimizer'])}, "
          f"{pv(X['nmae']['test']['p'])}). Figure 2 shows the two spreads for every series.")
    doc.figure(figs.spreads(), "Spread of test nRMSE of LightGBM across validation protocols (random search) "
               "and across search algorithms (protocol P2), mean of 2018 and 2019.", 114)
    doc.p("P1 is both short and in winter. Re-scoring shorter windows of the validation year over the whole grid, "
          f"with training data unchanged (Fig. 3), the 2019 LightGBM penalty against 12 months was {pct(lw['2'])} "
          f"for two months, {pct(lw['3'])} for three and {pct(lw['6'])} for six (2020: {pct(lw20['2'])}, "
          f"{pct(lw20['3'])}, {pct(lw20['6'])}), and all six two-month positions were penalised. For LightGBM, "
          "window length rather than season is the main cause; the ELM penalty depended strongly on the start "
          "month.")
    doc.figure(figs.windows(), "Extra test error from a validation window shorter than 12 months, training data "
               "held fixed (test year 2019).", 106)
    doc.h2("Robustness and Limits of the Finding")
    settings = [("primary_lgb", "Primary"), ("budget20_lgb", "20 eval."), ("budget100_lgb", "100 eval."),
                ("stress2020_lgb", "2020"), ("replication_elm", "ELM"), ("stress2020_elm", "ELM 2020")]
    hs = [st[k]["H1"] for k, _ in settings]
    rows = [["Spread (%)"] + [n for _, n in settings],
            ["Protocols"] + [f"{h['mean_protocol_spread_pct']:.2f}" for h in hs],
            ["Algorithms"] + [f"{h['mean_optimizer_spread_pct']:.2f}" for h in hs],
            ["Protocols larger"] + [f"{h['test']['n_positive']}/{h['test']['n']}" for h in hs],
            ["*p*"] + [pc(h["test"]["p"]) for h in hs]]
    fr = X["elm_without_FR_solar"]
    doc.p(f"The ordering held for LightGBM in every setting of Table {doc.tables + 1}, in all four countries and "
          f"with any one series left out; the protocol spread was {min(under_algo):.2f}–{max(under_algo):.2f}% "
          f"under each algorithm and the algorithm spread {min(under_proto):.2f}–{max(under_proto):.2f}% under "
          "each protocol. The ELM does **not** replicate H1: its mean spreads order the same way but not "
          f"significantly, and without French solar they are equal ({pct(fr['protocol'])} and "
          f"{pct(fr['optimizer'])}).")
    doc.table("Mean spread of test nRMSE across protocols and across algorithms (LightGBM unless marked ELM; "
              "test years 2018 and 2019 unless stated).", rows, [28, 15, 15, 16, 15, 14, 18], "lrrrrrr")
    doc.p(f"Within each series, the search seed (with its interactions) accounted for {100 * V['seed']:.0f}% of "
          f"the variance of LightGBM test error, the protocol {100 * V['protocol']:.0f}% and the algorithm "
          f"{100 * V['optimizer']:.1f}%, so single-run comparisons of optimisers are unreliable. Averaging the "
          "ten best random-search configurations [@caruana2004] lowered LightGBM error on all 12 series (mean "
          f"{pct(-ens['mean'])}, {pv(ens['p'])}) but did not help the ELM ({ense['mean']:+.2f}%, "
          f"{pv(ense['p'])}).")
    REPLICATION(doc)

    doc.h1("Discussion and Conclusion")
    doc.p("For an operator retraining a day-ahead boosted-tree forecaster, the data suggest validating on a "
          "full year, where one hold-out did as well as four rolling origins, and then averaging the best few "
          "configurations; the optimiser offers less. The small optimiser effect agrees with [@perez2026], and "
          "the loss of validation gains on later data is consistent with over-tuning [@schneider2025].")
    doc.p("**Limitations.** No weather forecasts are used; only two learners and grids of at most five "
          "dimensions were studied, and guided search may gain more in larger spaces; control parameters of "
          "the metaheuristics were not tuned; the series are European and not independent; and all of day "
          "*D*−1 is assumed available. In conclusion, for boosted trees a short recent hold-out cost more than "
          "the choice among seven search algorithms could recover, while among full-year protocols the "
          "differences were small and for the ELM the comparison was inconclusive.")
    doc.small("**Data and code availability.** Data: Open Power System Data [@opsd2020]. Code and results are "
              "available from the corresponding author on request.")
    doc.small("**Acknowledgments.** This study received no funding. An AI assistant (Claude Code, Anthropic) was "
              "used to design and implement the experiments, run the analysis and draft the manuscript. The "
              "authors are responsible for the content of the article.")
    doc.small("**Disclosure of Interests.** The authors have no competing interests to declare that are "
              "relevant to the content of this article.")
    doc.references()
    out = MS / "SAGAR2027_Manuscript_template.docx"
    if who:
        out = MS / "final" / "SAGAR2027_paper.docx"
        out.parent.mkdir(exist_ok=True)
    pages = doc.save(out)
    print("written", out, "pages", pages, "references", len(doc.cited))


def REPLICATION(doc):
    """Section on the eight further countries; written once their results exist."""


if __name__ == "__main__":
    main()
