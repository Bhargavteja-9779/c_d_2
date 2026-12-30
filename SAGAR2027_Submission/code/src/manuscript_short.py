"""8-page version of the manuscript. Same result files as manuscript.py; no new experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).parent))
import docstyle  # noqa: E402
import manuscript as full  # noqa: E402

ROOT, RESULTS, TABLES, MS = full.ROOT, full.RESULTS, full.TABLES, full.MS
pct, pv = full.pct, full.pv

# narrower figures than in the full version
for key, width in (("protocols", 4.9), ("spread", 5.2), ("windows", 5.3)):
    file, caption, _ = full.FIGURES[key]
    full.FIGURES[key] = (file, caption, width)

full.TABLE_CAPTIONS.update({
    "s_accuracy": ("short_accuracy", "Test nRMSE (%), mean of 2018 and 2019 over four countries. Tuned models: random search, 50 evaluations."),
    "s_protocols": ("short_protocols", "Validation protocols against the full-year hold-out (random search, 50 evaluations). Positive values are worse."),
    "s_optimizers": ("short_optimizers", "LightGBM: search algorithms against random search (protocol P2, 50 evaluations). Negative differences favour the algorithm."),
    "s_robust": ("short_robust", "Mean spread of test nRMSE across protocols and across algorithms."),
})


def tables(st):
    a = pd.read_csv(TABLES / "accuracy_by_target.csv").set_index(["model", "target"])
    models = [("persistence-168h", "Persistence (168 h)"), ("ridge", "Ridge regression"), ("mlp", "MLP, tuned"),
              ("lightgbm-default", "LightGBM, default"), ("ELM-tuned-P2", "ELM, tuned (P2)"),
              ("LightGBM-tuned-P2", "LightGBM, tuned (P2)")]
    pd.DataFrame([{"Model": n, **{t.title(): f"{100 * a.loc[(k, t)].rmse:.2f}" for t in ("load", "solar", "wind")}}
                  for k, n in models]).to_csv(TABLES / "short_accuracy.csv", index=False)

    names = {"P1": "P1 recent (2 months)", "P3": "P3 rolling origin", "P4": "P4 shuffled days"}
    rows = []
    for p, n in names.items():
        row = {"Protocol": n}
        for key, lab in (("primary_lgb", "LightGBM"), ("replication_elm", "ELM")):
            h = st[key]["protocols_vs_P2"][p]
            row[f"{lab}: difference (%) [95 % CI]"] = f"{h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]"
            row[f"{lab}: Holm p"] = "<0.001" if h["p_holm"] < 0.001 else f"{h['p_holm']:.3f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "short_protocols.csv", index=False)

    g = st["primary_lgb"]["H3"]
    rows = []
    for o, h in st["primary_lgb"]["H2"].items():
        rows.append({"Optimiser": o,
                     "Test difference (%) [95 % CI]": f"{h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]",
                     "Holm p": f"{h['p_holm']:.3f}",
                     "Gain on validation (%)": f"{g['gain_val_pct'][o]:.2f}",
                     "Gain on test (%)": f"{g['gain_test_pct'][o]:.2f}"})
    pd.DataFrame(rows).to_csv(TABLES / "short_optimizers.csv", index=False)

    rows = []
    for key, lab in (("primary_lgb", "LightGBM, primary"), ("budget20_lgb", "LightGBM, 20 evaluations"),
                     ("budget100_lgb", "LightGBM, 100 evaluations"), ("stress2020_lgb", "LightGBM, 2020"),
                     ("replication_elm", "ELM, 2018-2019"), ("stress2020_elm", "ELM, 2020")):
        h = st[key]["H1"]
        rows.append({"Setting": lab, "Protocols (%)": f"{h['mean_protocol_spread_pct']:.2f}",
                     "Algorithms (%)": f"{h['mean_optimizer_spread_pct']:.2f}",
                     "Series with protocols larger": f"{h['test']['n_positive']}/{h['test']['n']}",
                     "p": "<0.001" if h["test"]["p"] < 0.001 else f"{h['test']['p']:.3f}"})
    pd.DataFrame(rows).to_csv(TABLES / "short_robust.csv", index=False)


def build_text() -> str:
    st = json.loads((RESULTS / "statistics.json").read_text())
    w = json.loads((RESULTS / "windows.json").read_text())
    rc = json.loads((RESULTS / "review_checks.json").read_text())
    tm = json.loads((RESULTS / "timing.json").read_text())
    met = json.loads((RESULTS / "metrics.json").read_text())
    tables(st)
    P, E = st["primary_lgb"], st["replication_elm"]
    H1, H2, H3, PR = P["H1"], P["H2"], P["H3"], P["protocols_vs_P2"]
    R, Re = st["robustness"]["lgb"], st["robustness"]["elm"]
    ex, V = st["exhaustive"]["lgb"], st["variance_shares"]["lgb_primary"]
    gains = [-v["mean"] for v in H2.values()]
    ens = ex["ensemble"]["P2"]
    b20 = st["budget20_lgb"]["H2"]["TPE"]
    under_algo = rc["lgb"]["protocol_spread_under_each_algorithm"].values()
    under_proto = rc["lgb"]["optimizer_spread_under_each_protocol"].values()
    nr = lambda m: 100 * met[f"{m}|load"]["nrmse"]

    # the abstract is shared with the full version, so the two cannot drift apart
    long_text = full.build_text()
    abstract = long_text.split("**Abstract:** ", 1)[1].split("\n\n**Keywords:**", 1)[0]
    keywords = long_text.split("**Keywords:** ", 1)[1].split("\n", 1)[0]

    body = f"""# 1. Introduction

Short-term forecasts of electricity demand, solar and wind generation support unit commitment, reserve sizing and market bidding [@hong2016tut; @hong2016gef]. Forecasting models have hyperparameters, and tuning them with metaheuristics is common [@mumtahina2024]. A tuning run has two parts: a *search algorithm* that proposes configurations and a *validation protocol* that scores them on held-out data. Comparisons usually vary the first, although for time series the hold-out design is known to affect performance estimates [@tashman2000; @bergmeir2012; @cerqueira2020]. We ask which of the two matters more for out-of-sample error.

The closest study compared seven optimisers for one-hour-ahead solar irradiance forecasting with deep networks at one site [@perez2026]; differences were small or absent, depending on the fidelity of the objective. Here (i) the validation protocol is an experimental factor compared directly with the algorithm, (ii) every configuration is evaluated, so searches are replayed against complete error tables in the manner of tabular benchmarks [@klein2019] and the best possible choice is known, and (iii) day-ahead load, solar and wind are covered for four countries. Random search is a strong baseline [@bergstra2012], several metaphor-based optimisers have been criticised for weak novelty [@sorensen2015; @camacho2023], and selecting on finite validation data can over-fit [@cawley2010; @schneider2025; @nagler2024]. No new optimiser is proposed; the contribution is controlled evidence on where tuning effort pays off.

# 2. Data and method

## 2.1 Data and task

We use hourly load, solar and onshore wind generation from Open Power System Data, release 2020-10-06 [@opsd2020; @wiese2019], for Germany (DE), France (FR), Great Britain (GB) and Spain (ES), January 2015 to September 2020: the four largest-load countries having all three series with under 1 % missing values. All 24 hours of day $D$ are forecast at the end of day $D-1$ from 16 inputs: lagged values (24 to 336 h), statistics of earlier days and calendar terms. No weather forecasts are used, and no input uses day $D$ or later (verified by an automated test). Test years 2018 and 2019 are primary; January to September 2020 is a stress set.

## 2.2 Validation protocols

For test year $Y$ and $v=Y-1$, all protocols use only data before $Y$ (Figure {{fig:protocols}}): **P1** validates on November and December of $v$; **P2** on the whole of year $v$; **P3** on four quarterly rolling origins in $v$; **P4** on a random 20 % of earlier days, which leaks temporal context. The chosen configuration is refitted on all data before $Y$ and scored once on $Y$. The score is the root-mean-square error divided by the series mean before $Y$ (nRMSE).

{{figure:protocols}}

## 2.3 Learners and search algorithms

**LightGBM** [@ke2017]: learning rate {{0.02, 0.05, 0.1, 0.2}}, leaves {{7, 15, 31, 63}}, minimum leaf samples {{5, 20, 80, 320}}, feature fraction {{0.6, 1}}, rounds {{25, 50, 100, 200, 400}} (640 configurations). **Extreme learning machine (ELM)** [@huang2006]: hidden units {{50, 100, 200, 400, 800}}, eight input scales from 0.03 to 3 and nine ridge penalties from $10^{{-6}}$ to $10^2$ (360 configurations).

Every configuration is trained under every protocol. Seven algorithms are then replayed on the tables: random search, TPE [@bergstra2011; @akiba2019], PSO [@kennedy1995], GA [@holland1992], DE [@storn1997], GWO [@mirjalili2014] and WOA [@mirjalili2016], with standard control parameters, 50 seeds and budgets of 20, 50 and 100 *distinct* configurations. Population methods (10 individuals, positions rounded to the grid) are restarted with memory kept when they stall, so all use the full budget. The *selection gap* is the excess test error of the best configuration on validation over the best configuration on test data; no search algorithm can remove it.

## 2.4 Hypotheses and statistics

Written before any model was trained: **H1** the spread (maximum minus minimum) of test error across protocols (random search) exceeds that across algorithms (protocol P2); **H2** no algorithm beats random search; **H3** gains over random search are smaller on test than on validation data. The primary setting is LightGBM with 50 evaluations. The unit of analysis is the series ($n=12$), averaged over seeds and years. We use two-sided Wilcoxon signed-rank tests [@wilcoxon1945; @demsar2006] with Holm correction and bootstrap 95 % confidence intervals.

**Departures from the protocol.** The restart rule was added before any result, after a dry run. The first full run showed an ELM failure: non-zero night values in French solar data made a near-constant input extreme. Standardised inputs are now clipped to ±5 for the ELM and the reference models, the perceptron (MLP) is tuned, and those results were recomputed; LightGBM was unaffected. The window-length test and robustness checks were added after the first results and are exploratory.

# 3. Results

## 3.1 Accuracy

For load, tuned LightGBM has the lowest error ({pct(nr('LightGBM-tuned-P2'))} against {pct(nr('mlp'))} for the MLP and {pct(nr('ridge'))} for ridge regression with penalty 1). Without weather inputs, simpler models match or beat it for solar and wind (Table {{tab:s_accuracy}}), so those series show how tuning behaves rather than which forecaster is best.

{{table:s_accuracy}}

## 3.2 Search algorithms

All guided algorithms reached lower validation error than random search. For LightGBM their mean test advantage was {min(gains):.2f}-{max(gains):.2f} %, none significant after Holm correction (Table {{tab:s_optimizers}}); the same held for the ELM. This is not equivalence: several unadjusted intervals exclude zero, and at 20 evaluations TPE did beat random search ({pct(b20['mean'])}, adjusted {pv(b20['p_holm'])}). The mean validation gain of {pct(H3['mean_gain_val_pct'])} fell to {pct(H3['mean_gain_test_pct'])} on test data ({pv(H3['test']['p'])}), supporting H3, although this shrinkage was not significant at 20 or 100 evaluations or in 2020.

{{table:s_optimizers}}

## 3.3 Validation protocols

For LightGBM, test error varied by {pct(H1['mean_protocol_spread_pct'])} across protocols and {pct(H1['mean_optimizer_spread_pct'])} across algorithms; the protocol spread was larger for {H1['test']['n_positive']} of 12 series (Figure {{fig:spread}}; {pv(H1['test']['p'])}, rank-biserial r = {H1['test']['rank_biserial']:.2f}), supporting H1. Table {{tab:s_protocols}} shows that the two-month hold-out drives this: P1 was worse than P2 on every series. Without P1 the protocol spread is {pct(R['without_P1']['mean_pct'])}, no larger than the algorithm spread, and between P2 and P3 it is {pct(R['P2_vs_P3_only']['mean_pct'])} although P3 needs four times as many fits. The selection gap was {pct(ex['selection_gap_pct']['P2'])} for P2 and {pct(ex['selection_gap_pct']['P1'])} for P1.

{{figure:spread}}

{{table:s_protocols}}

**Length or season?** Because P1 is both short and in winter, the full-year models were re-scored on shorter windows of the same year with training data unchanged (Figure {{fig:windows}}). In 2019 the LightGBM penalty against 12 months was {pct(w['lgb_2019']['mean_penalty_by_months']['2'])} for two months, {pct(w['lgb_2019']['mean_penalty_by_months']['3'])} for three and {pct(w['lgb_2019']['mean_penalty_by_months']['6'])} for six, and LightGBM paid a penalty at all six positions of the two-month window (the ELM did not at every position). For LightGBM, length rather than the particular season is the main cause.

{{figure:windows}}

## 3.4 Robustness and limits of the finding

For LightGBM the ordering held at every budget, in each test year, in 2020 (Table {{tab:s_robust}}), in all four countries and with any one series left out. The protocol spread was {min(under_algo):.2f}-{max(under_algo):.2f} % under each algorithm and the algorithm spread {min(under_proto):.2f}-{max(under_proto):.2f} % under each protocol.

The ELM does **not** replicate H1. Its spreads were {pct(E['H1']['mean_protocol_spread_pct'])} (protocols) and {pct(E['H1']['mean_optimizer_spread_pct'])} (algorithms), {pv(E['H1']['test']['p'])}, with the mean driven by French solar. The algorithm mattered more for load ({pct(Re['by_target']['load']['optimizer_pct'])} against {pct(Re['by_target']['load']['protocol_pct'])}) and the protocol more for solar and wind.

{{table:s_robust}}

The random seed of the search explained {100 * V['seed']:.0f} % of the within-series variance of LightGBM test error, the protocol {100 * V['protocol']:.0f} % and the algorithm {100 * V['optimizer']:.1f} %, so single-run comparisons of optimisers are unreliable. Averaging the ten best random-search configurations, a known ensemble method [@caruana2004], lowered LightGBM error on all 12 series (mean {pct(-ens['mean'])}, {pv(ens['p'])}), more than any change of algorithm. The full LightGBM grid takes about {tm['lgb']['full_grid_seconds']:.0f} s per split on one CPU thread.

# 4. Discussion and limitations

For gradient-boosted trees these data suggest: validate on a window that covers a year; average the best few configurations; only then consider the search algorithm. That a two-month window selects less reliably than a year is expected in direction; what is measured here is its size relative to the choice of optimiser. The small optimiser effect and the large seed effect agree with [@perez2026], and the loss of validation gains on later data is consistent with over-tuning [@schneider2025]. A claimed optimiser improvement of a fraction of a percent from one split and one seed lies within the variation seen here.

**Limitations.** No weather forecasts are used, and results could differ with them. Only two learners and grids of at most five dimensions were studied; guided search may gain more in large or continuous spaces. Control parameters of the metaheuristics were not tuned. The 12 series come from four European countries and are not independent. Inputs assume that all of day $D-1$ is available, which is optimistic. The data contain reporting artefacts, including a 158 GW French load reading in 2020; the 2020 result holds without that series.

# 5. Conclusion

Across twelve energy series, the validation window mattered more than the search algorithm for gradient-boosted trees, mainly because a two-month hold-out chose worse configurations. Among year-long temporal protocols and among seven algorithms the differences were small. The extreme learning machine showed no such ordering. Future work should use archived weather forecasts, deep forecasters and continuous search spaces.

# Declarations {{-}}

**Consent for publication.** Not applicable. **Availability of data and materials.** Data: Open Power System Data [@opsd2020]. Code and results: from the corresponding author. [Add repository link.] **Funding.** [State source or "None".] **Conflict of interest.** The authors declare none. [Confirm.]

**Use of AI tools.** An AI assistant (Claude Code, Anthropic) was used to design and implement the experiments, run the analysis and draft the manuscript. [Authors: adapt to the publisher's policy and confirm you have checked the work and take responsibility for it.]

# References {{-}}
"""
    head = f"""---
title: "{full.TITLE}"
---

::: {{custom-style="Author"}}
[Author name(s)]\\
[Affiliation(s)]\\
Corresponding author: [e-mail]
:::

**Abstract:** {abstract}

**Keywords:** {keywords}

"""
    return head + body


def main():
    text = full.assemble(build_text(), require_all=False)
    out = MS / "SAGAR2027_Manuscript_short.docx"
    docstyle.convert(text, out, ROOT)
    doc = Document(str(out))  # a little air under each table
    for table in doc.tables:
        nxt = table._tbl.getnext()
        if nxt is not None and nxt.tag.endswith("}p"):
            Paragraph(nxt, doc._body).paragraph_format.space_before = Pt(8)
    doc.save(str(out))
    print("written", out)


if __name__ == "__main__":
    main()
