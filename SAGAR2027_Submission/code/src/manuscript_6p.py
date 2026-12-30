"""Six-page manuscript in the conference template. Numbers come from result files."""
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
    ext = json.loads((RESULTS / "ext_statistics.json").read_text())
    N, Ne, WD, RV = ext["new"]["lgb"], ext["new"]["elm"], ext["window"], ext["reserve"]
    weather = ext.get("weather", {}).get("lgb")
    res = pd.read_csv(TABLES / "ext_reserve.csv")
    mw = {k: g.pivot(index="country", columns="strategy", values="total_mw") for k, g in res.groupby("set")}
    d_p1 = mw["new"]["P1 best"] - mw["new"]["P2 best"]
    d_mbes = mw["new"]["P2 best"] - mw["new"]["P2 MBES"]
    d_top = mw["new"]["P2 best"] - mw["new"]["P2 top10"]
    old_p1 = mw["original"]["P1 best"] - mw["original"]["P2 best"]
    assert (d_p1 > 0).all() and N["C1"]["supported"] and N["C2"]["supported"] and N["C4"]["supported"]
    assert not N["C3"]["supported"] and N["C5"]["p_holm"] >= 0.05 and WD["W1"]["supported"]
    assert RV["S1"]["supported"] and RV["S2"]["supported"]
    gains = sorted(-v["mean"] for v in N["C3"]["optimizers"].values())
    old_gains = sorted(-v["mean"] for v in H2.values())
    worst_adj = max(v["p_holm"] for v in N["C3"]["optimizers"].values())
    two = WD["new"]["2"]

    # author details stay out of the repository: with data/authors.json the filled copy goes to manuscript/final/
    private = data.ROOT / "data" / "authors.json"
    who = json.loads(private.read_text()) if private.exists() and "--anonymous" not in sys.argv else {}
    doc = lncs.Paper("Optimiser or Validation Window?", who.get("running", "[Author names]"))
    doc.front(
        "Optimiser or Validation Window? Metaheuristic Tuning of Day-Ahead Load, Solar and Wind Forecasts in "
        "Twelve European Countries",
        "Day-ahead forecasts of load, solar and wind decide how much reserve a power system holds. Their "
        "hyperparameters are often tuned with metaheuristics, while the validation data that steer the search "
        "receive little attention. We cross four validation protocols with random search, TPE and five "
        "metaheuristics, using identical error tables and 50 seeds, for gradient-boosted trees and an extreme "
        "learning machine on 36 hourly series: 12 from four countries for the main study and 24 from eight "
        "further countries under a protocol fixed in advance. For boosted trees, test error varied by "
        f"{pct(H1['mean_protocol_spread_pct'])} across protocols and {pct(H1['mean_optimizer_spread_pct'])} "
        f"across algorithms in the first set, and by {pct(N['C1']['mean_protocol_spread_pct'])} against "
        f"{pct(N['C1']['mean_optimizer_spread_pct'])} in the new one. Validating on two months instead of a full "
        f"year raised error by {pct(N['C2']['mean'])} and, on a reserve proxy, raised the requirement in all "
        f"eight new countries ({d_p1.sum():.0f} MW in total). The cost of a short window could be estimated from "
        f"validation data alone (Spearman {two['spearman']:.2f}). In the new countries guided search did beat "
        f"random search, but only by {gains[0]:.2f}–{gains[-1]:.2f}%. Averaging good configurations lowered "
        f"error by a further {pct(-N['C4']['mean'], 1)}. Fix the validation window before changing the "
        "optimiser.",
        "Hyperparameter optimisation, Metaheuristics, Time-series validation, Operating reserve, "
        "Load forecasting, Renewable energy forecasting.",
        **{k: who[k] for k in ("authors", "addresses") if k in who})

    doc.h1("Introduction")
    doc.p("Day-ahead forecasts of electricity demand and of solar and wind generation drive unit commitment, "
          "market bidding and the reserve held against forecast errors [@hong2016; @holttinen2012]. Tuning "
          "forecasting models with metaheuristics is common [@mumtahina2024]. A tuning run has two parts: a "
          "*search algorithm* that proposes configurations and a *validation protocol* that scores them on "
          "held-out data. Comparisons usually vary the first, although for time series the hold-out design is "
          "known to affect performance estimates [@bergmeir2012].")
    doc.p("A recent benchmark of seven optimisers for solar irradiance forecasting at one site found small or no "
          "differences [@perez2026]; random search is a strong baseline [@bergstra2012], and selection on finite "
          "validation data can over-fit [@schneider2025]. We propose no new optimiser. We contribute (i) a "
          "controlled comparison of validation protocols and search algorithms on identical error tables; (ii) "
          "a confirmation in eight further countries with hypotheses fixed in advance; (iii) a reserve proxy "
          "that expresses the effect in megawatts; and (iv) a diagnostic that estimates, from one validation "
          "year, what a shorter window would cost.")

    doc.h1("Data and Method")
    doc.p("Figure 1 summarises the main study: validation protocol (A) and search algorithm (B) are crossed "
          "on the same series, grids and test years.")
    doc.figure(figs.architecture(), "Study design, drawn with the study's own data (panels 5-7: German load, 2019; "
               "P4 schematic).", 112)
    doc.h2("Data, Inputs and Validation Protocols")
    doc.p("Hourly load, solar and onshore wind generation come from Open Power System Data, release 2020-10-06 "
          "[@opsd2020], January 2015 to September 2020. The main study uses DE, FR, GB and ES, the four "
          "largest-load countries with all three series and under 1% missing values; the confirmation uses the "
          "next eight by the same rule (BE, CZ, AT, RO, GR, PT, BG, DK). All hours of UTC day *D* are forecast "
          "at the end of day *D*−1 from lags of 24, 48, 72, 168 and 336 h; previous-day mean, minimum and "
          "maximum; previous-week mean; seven-day mean of the same hour; sine and cosine of hour and day of "
          "year; weekday; and a weekend flag. Input gaps are filled from the same hour of an earlier day. Test "
          "years *Y* = 2018 and 2019 are primary; January to September 2020 is a stress set. The score is the "
          "root-mean-square error divided by the series mean before *Y* (nRMSE). **P1** validates on November "
          "and December of *Y*−1; **P2** on all of *Y*−1; **P3** pools four quarterly rolling origins in *Y*−1; "
          "**P4** validates on a random 20% of earlier days, which leaks temporal context. The chosen "
          "configuration is refitted on all data before *Y* and scored once on *Y*."
          + (" No weather forecasts are used. As an upper-bound check, the main series are also run with "
             "temperature, solar radiation, wind speed and cloud amount of the target hour from NASA POWER "
             "[@nasapower], which are reanalysis values, not forecasts." if weather else
             " No weather forecasts are used."))
    doc.h2("Learners, Search Algorithms and Ensembles")
    doc.p("LightGBM [@ke2017] (squared error on the standardised target, fixed seed) uses learning rate {0.02, "
          "0.05, 0.1, 0.2}, leaves {7, 15, 31, 63}, minimum leaf samples {5, 20, 80, 320}, feature fraction "
          "{0.6, 1} and rounds {25, 50, 100, 200, 400}. The extreme learning machine (ELM) [@huang2006] uses "
          "50 to 800 tanh units, eight input scales from 0.03 to 3 and nine ridge penalties from 10^−6^ to "
          "10^2^. The algorithms are random search, TPE [@bergstra2011] (Optuna [@akiba2019] defaults), PSO "
          "[@kennedy1995] (*w* = 0.729, *c*~1~ = *c*~2~ = 1.494), GA [@holland1992] (crossover 0.9, mutation "
          "1/*d*, one elite), DE [@storn1997] (*F* = 0.5, *CR* = 0.9), GWO [@mirjalili2014] and WOA "
          "[@mirjalili2016] (*b* = 1), with 10 individuals and a restart after 100 consecutive revisits. From "
          "the 50 configurations of a random search we also average the ten best, or apply month-block bagged "
          "ensemble selection (MBES): the 12 validation months are resampled 100 times, greedy forward "
          "selection [@caruana2004; @sun2011] runs for 10 steps on each resample, and the weights are averaged.")
    doc.h2("Reserve Proxy, Window Diagnostic and Statistics")
    doc.p("Net load is load minus solar and onshore wind; the **reserve proxy** is the 95th percentile of its "
          "under-forecast plus that of its over-forecast. For the **window diagnostic**, the configuration best "
          "on each two-month block of the validation year is compared, in the other months, with the one best "
          "on the other eleven. Written before training: **H1**, test error spreads more across protocols than "
          "across algorithms; **H2**, no algorithm beats random search; **H3**, gains over random search shrink "
          "from validation to test. A second protocol, fixed before any new-country model was trained, repeats "
          "H1 (**C1**) and H2 (**C3**) and adds: P1 is worse than P2 (**C2**); MBES beats the single best "
          "(**C4**) and differs from the top-ten average (**C5**); predicted and observed window penalties "
          "correlate (**W1**); P1 needs more reserve (**S1**) and MBES less (**S2**). A spread is maximum minus "
          "minimum over the random-search P2 value. Tests are two-sided Wilcoxon signed-rank [@wilcoxon1945] "
          "over series or countries, Holm-corrected within families. For the ELM and reference models, inputs "
          "were clipped to ±5 standard deviations after a first run failed on French solar data.")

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
    doc.p("Tuned LightGBM has the lowest load error (Table 1). Without weather inputs, simpler models match "
          "it for solar and wind, so those series show how tuning behaves rather than which forecaster is best. "
          f"Tuning with P2 reduced LightGBM nRMSE by {pct(g2)} against default settings, with P1 by only "
          f"{pct(g1)}.")
    doc.table("Test nRMSE (%), mean of 2018 and 2019 over the four main countries. Tuned: random search, 50 "
              "evaluations; persistence: the better of 24 h and 168 h.", rows,
              [19, 17, 15, 15, 20, 15, 20], "lrrrrrr")
    doc.h2("Validation Window Against Optimiser")
    p1 = PR["P1"]
    doc.p(f"LightGBM test error varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and "
          f"{pct(H1['mean_optimizer_spread_pct'])} across algorithms, more for protocols in "
          f"{H1['test']['n_positive']} of 12 series ({pv(H1['test']['p'])}; H1). The two-month hold-out drives "
          f"this: against P2, P1 changed error by {p1['mean']:+.2f}% (Holm {pv(p1['p_holm'])}), P3 by "
          f"{PR['P3']['mean']:+.2f}% and P4 by {PR['P4']['mean']:+.2f}%. With training data unchanged, the 2019 "
          f"penalty of a short window against 12 months was {pct(lw['2'])} for two months, {pct(lw['3'])} for "
          f"three and {pct(lw['6'])} for six, so length rather than winter alone is the cause. Guided "
          f"algorithms lowered test error against random search by {old_gains[0]:.2f}–{old_gains[-1]:.2f}%, "
          "none significantly after correction, and their validation gain of "
          f"{pct(H3['mean_gain_val_pct'])} shrank to {pct(H3['mean_gain_test_pct'])} on test data "
          f"({pv(H3['test']['p'])}; H3). Evaluating all 640 configurations instead of 50 random ones gained "
          f"only {pct(-full_grid['mean'])} ({pv(full_grid['p'])}).")

    doc.h2("Confirmation in Eight New Countries")
    c1, c2, c4, c5 = N["C1"], N["C2"], N["C4"], N["C5"]
    pr = N["descriptive_protocols_vs_P2"]
    H3n = N["descriptive_H3"]
    doc.p(f"**C1 holds** (Fig. 2a): the protocol spread averaged {pct(c1['mean_protocol_spread_pct'])} against "
          f"{pct(c1['mean_optimizer_spread_pct'])} for algorithms and was larger in {c1['n_positive']} of 24 "
          f"series ({pv(c1['p_holm'])}) and in all eight countries. **C2 holds**: P1 raised test error by "
          f"{pct(c2['mean'])} ({c2['n_positive']} series, {pv(c2['p_holm'])}), whereas rolling origins (P3) "
          f"differed from P2 by {pr['P3']['mean']:+.2f}% ({pv(pr['P3']['p'])}) and shuffled days (P4) were "
          f"worse by {pct(pr['P4']['mean'])}. **C3 does not hold**: all six guided algorithms beat random "
          f"search (adjusted p ≤ {worst_adj:.3f}), by {gains[0]:.2f}–{gains[-1]:.2f}%. Differences of similar "
          "size in the main study were not significant with 12 series, so H2 should be read as a small effect, "
          f"not no effect. Gains again shrank from validation ({pct(H3n['mean_gain_val_pct'])}) to test "
          f"({pct(H3n['mean_gain_test_pct'])}). **C4 holds**: MBES lowered error by {pct(-c4['mean'])} against "
          f"the single best configuration ({c4['n_negative']} series, {pv(c4['p_holm'])}). **C5** found no "
          f"difference from the plain top-ten average ({c5['mean']:+.2f}%, {pv(c5['p_holm'])}), which is "
          f"therefore enough for boosted trees; for the ELM, MBES was {pct(-Ne['C5']['mean'])} better "
          f"({pv(Ne['C5']['p_holm'])}).")
    doc.figure(figs.evidence(), "(a) Spread of test nRMSE across protocols and across algorithms, 36 series. (b) "
               "Change in the reserve proxy from two months (P1) instead of a year (P2); original: 2019.", 112)

    doc.h2("What It Means for the Grid")
    doc.p(f"Choosing on two months raised the reserve proxy in all eight new countries (**S1 holds**: "
          f"{pct(RV['S1']['mean_relative_change_pct'], 1)} on average, {pv(RV['S1']['p'])}; Fig. 2b), together "
          f"{d_p1.sum():.0f} MW on a requirement of {mw['new']['P2 best'].sum() / 1000:.1f} GW. In the main "
          f"countries it rose in {int((old_p1 > 0).sum())} of four. Averaging helps in the same currency: MBES "
          f"needed {d_mbes.sum():.0f} MW less than the single best (**S2 holds**, {pv(RV['S2']['p'])}) and the "
          f"top-ten average {d_top.sum():.0f} MW less. The cost of a short window can also be seen in advance "
          f"(**W1 holds**): across the 24 new series the predicted and observed penalties correlated (Spearman "
          f"{two['spearman']:.2f}, {pv(two['p'])}), with means of {pct(two['mean_predicted_pct'])} and "
          f"{pct(two['mean_observed_pct'])}. In the 12 main series the correlation was weaker "
          f"({WD['original']['2']['spearman']:.2f}, {pv(WD['original']['2']['p'])}).")

    doc.h2("Robustness")
    others = [st[k]["H1"] for k in ("budget20_lgb", "budget100_lgb", "stress2020_lgb")]
    worst_p = max(h["test"]["p"] for h in others)
    he, fr = Ne["C1"], X["elm_without_FR_solar"]
    doc.p("For LightGBM the protocol spread also exceeded the algorithm spread with 20 or 100 evaluations and in "
          f"2020 (p ≤ {worst_p:.3f}) and with any one main series left out. For the ELM the difference was not "
          f"significant in the main study ({pct(E['H1']['mean_protocol_spread_pct'])} against "
          f"{pct(E['H1']['mean_optimizer_spread_pct'])}; equal without French solar) but was in the new "
          f"countries ({pct(he['mean_protocol_spread_pct'])} against {pct(he['mean_optimizer_spread_pct'])}, "
          f"{pv(he['p'])}). Within a series, the search seed (with its interactions) accounted for "
          f"{100 * V['seed']:.0f}% of the variance of test error and the algorithm "
          f"{100 * V['optimizer']:.1f}%, so single-run comparisons of optimisers are unreliable."
          + WEATHER(weather))

    doc.h1("Discussion and Conclusion")
    doc.p("For an operator retraining day-ahead boosted-tree forecasters the results give an order of work. "
          "**First**, validate on a full year; one hold-out year did as well as four rolling origins. "
          "**Second**, average the ten best configurations instead of keeping one. **Third**, consider a guided "
          f"optimiser, which here added {gains[0]:.1f}–{gains[-1]:.1f}%.")
    doc.p("**Limitations.** Weather forecasts are not used; only two learners and low-dimensional grids were "
          "studied; metaheuristic control parameters were not tuned; the series are European, and those of one "
          "country are not independent; all of day *D*−1 is assumed available; and the reserve proxy ignores "
          "prices, offshore wind and the network. Across twelve countries, a short recent hold-out cost boosted "
          "trees several times more than the choice of search algorithm could recover.")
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


def WEATHER(w):
    """Sentences on the reanalysis-weather check, once its results exist."""
    if not w:
        return ""
    gain = w["accuracy_vs_no_weather_descriptive"]["by_target_pct"]
    m1, m2 = w["M1"], w["M2"]
    return (f" With reanalysis weather, an upper bound for forecasts, error changed by {gain['load']:+.1f}% for "
            f"load, {gain['solar']:+.1f}% for solar and {gain['wind']:+.1f}% for wind; the protocol spread "
            f"{'still exceeded' if m1['supported'] else 'did not significantly exceed'} the algorithm spread "
            f"({pv(m1['p'])}) and P1 changed error by {m2['mean']:+.2f}% ({pv(m2['p'])}).")


if __name__ == "__main__":
    main()
