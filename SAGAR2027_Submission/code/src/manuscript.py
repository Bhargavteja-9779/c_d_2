"""Assemble the manuscript. Every result number is read from results/ and tables/."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import docstyle  # noqa: E402
from references import REFS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, TABLES, MS = ROOT / "results", ROOT / "tables", ROOT / "manuscript"

TITLE = ("Optimiser or Validation Window? An Exhaustive-Grid Study of Hyperparameter Tuning "
         "for Day-Ahead Load, Solar and Wind Forecasting")

FIGURES = {
    "workflow": ("fig1_workflow", "Design of the study.", 6.3),
    "protocols": ("fig2_protocols", "Data used for fitting and validation by each protocol (test year 2019). P4 is drawn schematically.", 6.1),
    "gains": ("fig4_gains", "Mean gain of each guided algorithm over random search on validation and on test data (budget 50, protocol P2, 2018-2019).", 6.1),
    "budget": ("fig5_budget", "Effect of the evaluation budget, averaged over algorithms and series (protocol P2).", 6.1),
    "spread": ("fig3_spread", "Spread of test nRMSE across validation protocols and across search algorithms for each series. One ELM bar is cut at 10 %; its value is printed.", 6.2),
    "gap": ("fig6_selection_gap", "Selection gap: excess test error of the exhaustive validation optimum over the best configuration on test data.", 5.9),
    "scatter": ("fig7_val_test", "Validation and test nRMSE of all 640 LightGBM configurations for the series with median rank agreement under P2. Star: configuration selected by the protocol; dotted line: best test error in the grid.", 6.3),
    "windows": ("fig9_windows", "Test-error penalty of short validation windows with the training data held fixed (test year 2019).", 6.1),
    "errors": ("fig8_errors", "nRMSE by month and by hour of day for the exhaustive P2 LightGBM choice (2018-2019).", 6.1),
}
TABLE_CAPTIONS = {
    "data": ("table1_data", "Series used, 1 January 2015 to 30 September 2020."),
    "accuracy": ("table2_accuracy", "Test accuracy, mean of 2018 and 2019 over the four countries (nRMSE / nMAE, %). Tuned models: random search, budget 50."),
    "optimizers": ("table4_optimizers", "Search algorithms against random search (protocol P2, budget 50). Negative test differences favour the algorithm; positive gains are error reductions."),
    "protocols": ("table3_protocols", "Validation protocols (random search, budget 50; 2018-2019). Spearman correlation and selection gap use the whole grid."),
    "windows": ("table6_windows", "Test error of a shorter validation window relative to a 12-month window, training data fixed."),
    "sensitivity": ("table5_sensitivity", "Mean spread of test nRMSE across protocols and across algorithms in each setting."),
    "cost": ("table7_cost", "Cost on one CPU thread (DE load, training data before 2019)."),
}


def pct(x, d=2):
    return f"{x:.{d}f} %"


def pv(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def cost_table(t):
    rows = [{"Item": "LightGBM, full grid (640 configurations), one split", "Seconds": f"{t['lgb']['full_grid_seconds']:.0f}"},
            {"Item": "ELM, full grid (360 configurations), one split", "Seconds": f"{t['elm']['full_grid_seconds']:.0f}"}]
    for name, sec in t["search_overhead_seconds_budget50"].items():
        rows.append({"Item": f"{name}: search overhead for 50 evaluations (no model fitting)", "Seconds": f"{sec:.4f}"})
    rows.append({"Item": "Model fits per configuration: P1, P2, P4 / P3", "Seconds": "1 / 4 fits"})
    pd.DataFrame(rows).to_csv(TABLES / "table7_cost.csv", index=False)


def build_text() -> str:
    st = json.loads((RESULTS / "statistics.json").read_text())
    w = json.loads((RESULTS / "windows.json").read_text())
    tm = json.loads((RESULTS / "timing.json").read_text())
    met = json.loads((RESULTS / "metrics.json").read_text())
    cost_table(tm)
    P, E = st["primary_lgb"], st["replication_elm"]
    H1, H2, H3, PR = P["H1"], P["H2"], P["H3"], P["protocols_vs_P2"]
    R, Re = st["robustness"]["lgb"], st["robustness"]["elm"]
    ex, exe = st["exhaustive"]["lgb"], st["exhaustive"]["elm"]
    V = st["variance_shares"]
    B = st["budget"]
    gains = {o: -H2[o]["mean"] for o in H2}
    ens = ex["ensemble"]["P2"]
    nrmse = lambda m, t: 100 * met[f"{m}|{t}"]["nrmse"]
    min_holm = min(v["p_holm"] for v in H2.values())
    rc = json.loads((RESULTS / "review_checks.json").read_text())
    under_algo = rc["lgb"]["protocol_spread_under_each_algorithm"].values()
    under_proto = rc["lgb"]["optimizer_spread_under_each_protocol"].values()
    b20 = st["budget20_lgb"]["H2"]["TPE"]
    elm_min_holm = min(v["p_holm"] for v in E["H2"].values())

    abstract = f"""Metaheuristic hyperparameter tuning is widely used for energy forecasting, while the validation data that steer the search receive less attention. We compare the two sources of variation on day-ahead load, solar and wind forecasting for Germany, France, Great Britain and Spain. Every configuration of a gradient-boosted tree model and of an extreme learning machine was trained under four validation protocols, so that random search, a tree-structured Parzen estimator and five metaheuristics could be replayed on identical error tables with 50 seeds. For the tree model at 50 evaluations, test error varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and {pct(H1['mean_optimizer_spread_pct'])} across algorithms (12 series, Wilcoxon {pv(H1['test']['p'])}). The protocol effect came almost entirely from a two-month recent hold-out, which raised test error by {pct(PR['P1']['mean'])} against a full-year hold-out; without it the two spreads were similar ({pct(R['without_P1']['mean_pct'])} and {pct(R['optimizer']['mean_pct'])}). At 50 evaluations no algorithm beat random search after correction for multiple testing (mean gains {min(gains.values()):.2f}-{max(gains.values()):.2f} %), and the tree model's validation gains were about halved on test data. The extreme learning machine showed no overall difference between the two factors: the algorithm mattered more for load and the protocol more for solar and wind. For gradient-boosted trees, a validation window covering a full year is a more useful default than a more elaborate optimiser."""

    res = f"""# 5. Results

## 5.1 Forecast accuracy

Table {{tab:accuracy}} places the tuned models. For load, tuned LightGBM has the lowest error ({pct(nrmse('LightGBM-tuned-P2', 'load'))} nRMSE against {pct(nrmse('mlp', 'load'))} for the tuned perceptron and {pct(nrmse('ridge', 'load'))} for ridge regression), and tuning improves it from {pct(nrmse('lightgbm-default', 'load'))} with default settings. Solar and wind are a different case: without weather inputs ridge regression, the perceptron and the ELM match or beat LightGBM. The solar and wind series are therefore useful for studying how tuning behaves, not as evidence that tuned trees are the best forecaster for them.

{{table:accuracy}}

## 5.2 RQ1: search algorithms

Every guided algorithm reached a lower validation error than random search (Figure {{fig:gains}}). On test data the mean advantage of the LightGBM search was {min(gains.values()):.2f}-{max(gains.values()):.2f} % and none was significant after Holm correction (smallest adjusted {pv(min_holm)}), so H2 is not rejected at the primary budget. This is not proof of equivalence. Several unadjusted confidence intervals exclude zero in favour of the guided methods, the largest being TPE at {pct(H2['TPE']['mean'])} [{H2['TPE']['ci_low']:+.2f}, {H2['TPE']['ci_high']:+.2f}], and at a budget of 20 TPE did beat random search ({pct(b20['mean'])}, adjusted {pv(b20['p_holm'])}). The effect exists but is small. For the ELM no algorithm differed significantly either (smallest adjusted {pv(elm_min_holm)}).

H3 is supported in the primary setting: the average gain of {pct(H3['mean_gain_val_pct'])} in validation fell to {pct(H3['mean_gain_test_pct'])} on test data ({pv(H3['test']['p'])}; smaller on {H3['test']['n_negative']} of 12 series). The same holds for the ELM ({pct(E['H3']['mean_gain_val_pct'])} to {pct(E['H3']['mean_gain_test_pct'])}, {pv(E['H3']['test']['p'])}). The shrinkage was not significant at budgets of 20 ({pv(st['budget20_lgb']['H3']['test']['p'])}) or 100 ({pv(st['budget100_lgb']['H3']['test']['p'])}) or in 2020 ({pv(st['stress2020_lgb']['H3']['test']['p'])}). Raising the budget from 20 to 100 lowered validation error by {pct(B['lgb']['val_100'])} and test error by {pct(B['lgb']['test_100'])} for LightGBM (Figure {{fig:budget}}).

{{table:optimizers}}

{{figure:gains}}

{{figure:budget}}

## 5.3 RQ2: validation protocols

Across the four protocols the LightGBM test error varied by {pct(H1['mean_protocol_spread_pct'])} on average, against {pct(H1['mean_optimizer_spread_pct'])} across the seven algorithms; the protocol spread was larger for {H1['test']['n_positive']} of 12 series (Figure {{fig:spread}}; mean difference {pct(H1['test']['mean'])}, 95 % CI [{H1['test']['ci_low']:.2f}, {H1['test']['ci_high']:.2f}], {pv(H1['test']['p'])}, rank-biserial r = {H1['test']['rank_biserial']:.2f}). H1 is supported for this learner.

{{figure:spread}}

Table {{tab:protocols}} shows where the spread comes from. The two-month recent hold-out (P1) was worse than the full-year hold-out on all 12 series. Shuffled days (P4) were slightly worse, and rolling origin (P3) was indistinguishable from the full-year hold-out although it needs four times as many fits. Removing P1 leaves a protocol spread of {pct(R['without_P1']['mean_pct'])}, no larger than the optimiser spread ({pv(R['without_P1']['test']['p'])}), and between P2 and P3 alone it is only {pct(R['P2_vs_P3_only']['mean_pct'])}. The finding is therefore specific: a short validation window is costly, whereas the choice among year-long temporal protocols is not.

{{table:protocols}}

The same ordering appears after exhaustive search (Figure {{fig:gap}}): the selection gap was {pct(ex['selection_gap_pct']['P2'])} for P2 and {pct(ex['selection_gap_pct']['P1'])} for P1. No search algorithm can remove this part of the error. Searching the whole grid instead of 50 points changed P2 test error by {ex['exhaustive_vs_rs50']['P2']['mean']:+.2f} % ({pv(ex['exhaustive_vs_rs50']['P2']['p'])}).

{{figure:gap}}

{{figure:scatter}}

**Length or season?** P1 is both short and placed in November and December. To separate the two, the full-year hold-out models were re-scored on shorter windows of the same validation year, so that training data did not change (Table {{tab:windows}}, Figure {{fig:windows}}). For LightGBM in 2019 the penalty relative to 12 months was {pct(w['lgb_2019']['mean_penalty_by_months']['2'])} for two months, {pct(w['lgb_2019']['mean_penalty_by_months']['3'])} for three and {pct(w['lgb_2019']['mean_penalty_by_months']['6'])} for six, and every one of the six two-month positions carried a penalty. Window length, not the particular season, is the main cause. The ELM shows the same direction with smaller and less regular penalties.

{{table:windows}}

{{figure:windows}}

## 5.4 RQ3: robustness

Table {{tab:sensitivity}} repeats the comparison in other settings. For LightGBM the protocol spread exceeded the optimiser spread at every budget, in each test year and in the 2020 stress period. Leaving out any one series kept the ratio of the two between {R['loo_min_ratio']:.1f} and {R['loo_max_ratio']:.1f}. By series type the protocol and optimiser spreads were {pct(R['by_target']['load']['protocol_pct'])} and {pct(R['by_target']['load']['optimizer_pct'])} for load, {pct(R['by_target']['solar']['protocol_pct'])} and {pct(R['by_target']['solar']['optimizer_pct'])} for solar, and {pct(R['by_target']['wind']['protocol_pct'])} and {pct(R['by_target']['wind']['optimizer_pct'])} for wind. In 2020 the French load series contains a reading of 158 GW, far above its other values; without that series the spreads are {pct(rc['stress2020_without_FR_load']['protocol'])} and {pct(rc['stress2020_without_FR_load']['optimizer'])}. The result also does not depend on which factor is held fixed: the protocol spread was {min(under_algo):.2f}-{max(under_algo):.2f} % under each of the seven algorithms, and the optimiser spread {min(under_proto):.2f}-{max(under_proto):.2f} % under each of the four protocols. It held in both halves of the seeds and in {rc['lgb']['countries_with_protocol_larger']} of 4 countries when series were grouped by country (ELM: {rc['elm']['countries_with_protocol_larger']} of 4).

{{table:sensitivity}}

The ELM does **not** replicate H1 as a general statement. Its mean spreads were {pct(E['H1']['mean_protocol_spread_pct'])} (protocol) and {pct(E['H1']['mean_optimizer_spread_pct'])} (algorithm) with {pv(E['H1']['test']['p'])}, and the mean is driven by French solar; leaving that series out makes the two almost equal (ratio {Re['loo_min_ratio']:.2f}). For load the algorithm mattered more ({pct(Re['by_target']['load']['optimizer_pct'])} against {pct(Re['by_target']['load']['protocol_pct'])}), while for solar and wind the protocol did (wind: {pct(Re['by_target']['wind']['protocol_pct'])} against {pct(Re['by_target']['wind']['optimizer_pct'])}). Which factor deserves attention thus depends on the learner and the series.

The random seed of the search accounted for {100 * V['lgb_primary']['seed']:.0f} % of the within-series variance of LightGBM test error, the protocol for {100 * V['lgb_primary']['protocol']:.0f} % and the algorithm for {100 * V['lgb_primary']['optimizer']:.1f} % (ELM: {100 * V['elm_primary']['seed']:.0f}, {100 * V['elm_primary']['protocol']:.0f} and {100 * V['elm_primary']['optimizer']:.1f} %). Two tuning runs that differ only in seed can differ by more than two algorithms do on average, so single-run comparisons of optimisers are unreliable. Removing the restart rule changed mean test error of the population methods by less than {max(abs(v) for v in ex['no_restart']['test_change_pct'].values()) + 0.005:.2f} % for LightGBM, although GWO and WOA then used only about {ex['no_restart']['used_of_50']['GWO']:.0f} of 50 evaluations.

## 5.5 RQ4: cost and remaining errors

The algorithms differ little in cost relative to model fitting (Table {{tab:cost}}): TPE adds about {tm['search_overhead_seconds_budget50']['TPE']:.2f} s per 50 evaluations and the others a few milliseconds. The full LightGBM grid takes about {tm['lgb']['full_grid_seconds']:.0f} s per split on one thread. A cheaper improvement than any algorithm was to average the forecasts of the ten best configurations found by random search, a known ensemble-selection idea [@caruana2004] that needs no extra training: it lowered LightGBM test error on all 12 series under P2 (mean {pct(-ens['mean'])}, {pv(ens['p'])}). It did not help the ELM significantly ({pv(exe['ensemble']['P2']['p'])}).

{{table:cost}}

Errors are concentrated where inputs carry little information (Figure {{fig:errors}}). Load error is lowest at night; wind error is high at all hours and highest in winter months; solar error relative to mean generation peaks around midday. Solar and wind forecasts are also biased low for most series, which is consistent with installed capacity growing after the training period.

{{figure:errors}}

# 6. Discussion

**What should a practitioner change?** For the tree model, the order of priority suggested by these data is: (1) validate on a window of at least a year, or on several origins that together cover a year; (2) average the best few configurations instead of keeping only one; (3) only then consider the search algorithm, where TPE gave the largest, still small, gain. Random search is a defensible default, in line with [@bergstra2012].

**Relation to earlier work.** The near-absence of an optimiser effect agrees with the single-site solar study [@perez2026], including the observation that the seed explains more variance than the algorithm. Our results add that the validation window is a further factor that such comparisons should report, and that validation-set gains of guided search partly disappear on later data, which is the over-tuning described in [@schneider2025]. The ELM results set a limit: for load, the algorithm mattered more than the protocol.

**Scope of the finding.** That a two-month window selects less reliably than a twelve-month one is expected in direction. What the complete tables add is its size relative to the choice of optimiser, and the observation that a second year-long temporal design bought nothing for four times the fits. For grids of this size the optimiser question can also be avoided altogether, since evaluating every configuration took under two minutes per split.\n\n**For comparative studies.** A new optimiser that reports an improvement of a fraction of a percent from one validation split and one seed is within the variation measured here. Matched budgets, several seeds, a stated validation window and a comparison with random search would make such claims testable.

# 7. Limitations

- No weather forecasts are used. This limits solar and wind skill, and the ranking of factors could change with informative weather inputs.
- Two learners, grids of 360 and 640 points and at most five dimensions. In larger or continuous search spaces, or with deep networks, guided search may gain much more.
- Metaheuristics operate on a rounded grid with default control parameters; tuned or newer variants were not tested.
- Twelve series from four European countries, not independent of one another; the *p*-values are descriptive.
- Inputs assume that all data of day $D-1$ are available when day $D$ is forecast, which is optimistic for real-time publication delays.
- The data contain reporting artefacts (Sections 4.4 and 5.4) that were not corrected.
- The window ablation and several breakdowns were defined after seeing the first results.

# 8. Conclusion

With complete error tables for twelve energy series, the validation window mattered more than the search algorithm for gradient-boosted trees, mainly because a two-month recent hold-out selected clearly worse configurations. Among year-long temporal protocols and among the seven algorithms the differences were small, and the random seed outweighed both. For the extreme learning machine neither factor dominated. Future work should repeat the analysis with archived weather forecasts, deep forecasters and continuous search spaces.

# Declarations {{-}}

**Consent for publication.** Not applicable.

**Availability of data and materials.** The data are publicly available from Open Power System Data [@opsd2020]. Code, configuration and result files are available from the corresponding author. [Add a public repository link before submission.]

**Funding.** [State funding source, or "None".]

**Conflict of interest.** The authors declare no conflict of interest. [Authors to confirm.]

**Use of AI tools.** An AI assistant (Claude Code, Anthropic) was used to design and implement the experiments, run the analysis and draft the manuscript. [Authors: keep this statement, adapt it to the publisher's policy, and confirm that you have checked the work and take responsibility for it.]

**Acknowledgements.** [Optional.]

# References {{-}}
"""
    front = (MS / "front.md").read_text()
    head = f"""---
title: "{TITLE}"
---

::: {{custom-style="Author"}}
[Author name(s)]\\
[Affiliation(s)]\\
Corresponding author: [e-mail]
:::

**Abstract:** {abstract}

**Keywords:** hyperparameter optimisation; metaheuristics; random search; time-series validation; load forecasting; solar forecasting; wind forecasting; extreme learning machine.

"""
    return head + front + "\n" + res


def assemble(text: str, require_all: bool = True) -> str:
    """Number figures, tables and citations in order of appearance and insert them."""
    fig_order = re.findall(r"\{figure:(\w+)\}", text)
    tab_order = re.findall(r"\{table:(\w+)\}", text)
    for name in FIGURES if require_all else []:
        assert name in fig_order, f"figure {name} not placed"
    for n, name in enumerate(fig_order, 1):
        file, caption, width = FIGURES[name]
        text = text.replace(f"{{figure:{name}}}", f"![Figure {n}. {caption}](figures/{file}.png){{width={width}in}}")
        text = text.replace(f"{{fig:{name}}}", str(n))
    for n, name in enumerate(tab_order, 1):
        file, caption = TABLE_CAPTIONS[name]
        df = pd.read_csv(TABLES / f"{file}.csv", dtype=str, keep_default_na=False)
        lines = ["| " + " | ".join(df.columns) + " |"]
        widths = [max(len(str(c)) if len(str(c)) < 14 else 14, *(min(len(v), 40) for v in df[c]), 5)
                  for c in df.columns]
        lines.append("|" + "|".join("-" * w for w in widths) + "|")
        lines += ["| " + " | ".join(r) + " |" for r in df.astype(str).values.tolist()]
        block = f"::: {{custom-style=\"Table Caption\"}}\n**Table {n}.** {caption}\n:::\n\n" + "\n".join(lines) + "\n"
        text = text.replace(f"{{table:{name}}}", block)
        text = text.replace(f"{{tab:{name}}}", str(n))

    order: list[str] = []

    def cite(match):
        nums = []
        for key in [k.strip().lstrip("@") for k in match.group(1).split(";")]:
            assert key in REFS, f"unknown reference {key}"
            if key not in order:
                order.append(key)
            nums.append(order.index(key) + 1)
        return "\\[" + ", ".join(map(str, sorted(nums))) + "\\]"

    text = re.sub(r"\[(@[\w]+(?:;\s*@[\w]+)*)\]", cite, text)
    text += "\n" + "\n\n".join(f"::: {{custom-style=\"Bibliography\"}}\n\\[{i}\\] {REFS[k]}\n:::"
                               for i, k in enumerate(order, 1)) + "\n"
    unused = sorted(set(REFS) - set(order))
    if unused and require_all:
        print("references not cited:", unused)
    assert not re.search(r"\{(fig|tab|figure|table):", text), "unresolved placeholder"
    return text


def main():
    text = assemble(build_text())
    out = MS / "SAGAR2027_Manuscript.docx"
    docstyle.convert(text, out, ROOT)
    print("written", out)


if __name__ == "__main__":
    main()
