"""Statistics for the five extensions, as written in ../supplementary/PROTOCOL_EXTENSION.md.

    python src/ext_analysis.py {new,window,reserve,weather,deep,all} [--workers N]

Each section needs its error tables to be complete and adds its own key to
results/ext_statistics.json. Replays and selection weights are cached next to the error tables.
Entries called "exploratory" or "descriptive" were not hypotheses of the protocol.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import analysis  # noqa: E402
import data  # noqa: E402
import ext_run  # noqa: E402  (also registers the new countries in data.COUNTRIES)
import ext_select as sel  # noqa: E402
import grid  # noqa: E402
import optimizers as opt  # noqa: E402
import replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, TABLES, FIGS = ROOT / "results", ROOT / "tables", ROOT / "figures"
CACHES = {"original": data.ROOT / "cache", "new": ext_run.NEW_CACHE,
          "weather": ext_run.WEATHER_CACHE, "deep": data.ROOT / "cache" / "deep"}
NEW_TASKS, ORIGINAL = list(ext_run.NEW_TASKS), list(ext_run.ORIGINAL)
YEARS = [2018, 2019]
SEEDS = 50
MBES = "bag-greedy"
BLUE, ORANGE, VIOLET, INK, GREY = "#257de0", "#f47230", "#6a4ce2", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "hatch.linewidth": 0.5})


# ---------------------------------------------------------------- shared helpers

def missing(kind, tasks, learner):
    return [t for t in tasks if not (CACHES[kind] / f"{t}_{learner}.npz").exists()]


def require(kind, tasks, learner):
    gone = missing(kind, tasks, learner)
    if gone:
        raise FileNotFoundError(f"{kind}/{learner}: {len(gone)} of {len(tasks)} error tables missing, "
                                f"e.g. {gone[:4]}")


def pool_map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


def _replay(job):
    cache, task, learner, year, seeds = job
    grid.CACHE = cache                      # replay reads tables and writes its cache here
    return replay.cell((task, learner, year, seeds))[0]


def replay_all(kind, tasks, learner, workers):
    jobs = [(CACHES[kind], t, learner, y, SEEDS) for t in tasks for y in YEARS]
    rows = [r for out in pool_map(_replay, jobs, workers) for r in out]
    return pd.DataFrame(rows).sort_values(["task", "year", "protocol", "optimizer", "budget", "seed"])


def draws(learner):
    """The random-search draws of the main study: first 50 of the budget-100 run, one per seed."""
    shp = grid.shape(learner)
    cube = np.zeros(shp)
    return np.array([[np.ravel_multi_index(i, shp) for i in opt.run("RS", cube, 100, s)[:50]]
                     for s in range(SEEDS)])


def validation(z, year):
    """P2 validation-year forecasts for test year `year`, if the table holds them."""
    if f"val_pred_{year}" in z.files:
        return z[f"val_pred_{year}"], z[f"val_y_{year}"], z[f"val_time_{year}"]
    if f"pred_{year - 1}" in z.files:       # main-study tables: last year's test model is this P2 model
        return z[f"pred_{year - 1}"], z[f"y_{year - 1}"], z[f"time_{year - 1}"]
    return None


def _select(job):
    """Weights and test nRMSE of every rule (plus P1 selection) for each draw of one series-year."""
    cache, task, learner, year = job
    done = cache / f"select_{task}_{learner}_{year}_{SEEDS}.npz"
    if done.exists():
        return done
    z = np.load(cache / f"{task}_{learner}.npz")
    Pv, yv, tv = validation(z, year)
    month = sel.month_of(tv)
    Pt, yt, level = z[f"pred_{year}"], z[f"y_{year}"], float(z[f"level_{year}"])
    p1 = z[f"rmse_{year}_P1"]
    ids = draws(learner)
    weights, tests, names = [], [], None
    for seed, row in enumerate(ids):
        G, n = sel.monthly_grams(Pv[row], yv, month)
        w = sel.rules(G, n, seed)
        w["p1-best"] = sel.one(int(np.argmin(p1[row])), len(row))
        names = list(w)
        A = Pt[row].astype(np.float64)
        err = []
        for v in w.values():
            used = np.flatnonzero(v)
            err.append(np.sqrt(np.mean((v[used] @ A[used] - yt) ** 2)) / level)
        weights.append(np.stack(list(w.values())))
        tests.append(err)
    tmp = done.with_suffix(".tmp.npz")
    np.savez(tmp, names=np.array(names), ids=ids, weights=np.stack(weights), test=np.array(tests))
    tmp.rename(done)
    return done


def rule_errors(kind, tasks, learner, years, workers):
    """Long table: task, year, rule, test nRMSE (mean over draws)."""
    jobs = [(CACHES[kind], t, learner, y) for t in tasks for y in years]
    files = pool_map(_select, jobs, workers)
    rows = []
    for (_, task, _, year), f in zip(jobs, files):
        s = np.load(f)
        for name, v in zip(s["names"], s["test"].mean(0)):
            rows.append(dict(task=task, year=year, rule=str(name), test=float(v)))
    return pd.DataFrame(rows)


def check_alignment(raw, rules):
    """'best' and 'top10' must reproduce the replayed P2 random search; guards misaligned forecasts."""
    r = raw[(raw.budget == 50) & (raw.optimizer == "RS")]
    r = r[r.protocol.isin(["P1", "P2"])].groupby(["task", "year", "protocol"])[["test", "ens_test"]].mean()
    w = rules.pivot_table(index=["task", "year"], columns="rule", values="test")
    pairs = {"best": r.xs("P2", level=2).test, "top10": r.xs("P2", level=2).ens_test,
             "p1-best": r.xs("P1", level=2).test}
    worst = {k: float((w[k] / v.reindex(w.index) - 1).abs().max()) for k, v in pairs.items()}
    assert max(worst.values()) < 5e-3, f"selection weights disagree with the replay: {worst}"
    return worst


def per_series_rules(rules):
    return rules.groupby(["task", "rule"]).test.mean().unstack()


def change(new, ref):
    return 100 * (new - ref) / ref


def with_country(diff):
    """Per-series test plus the country-level sensitivity check."""
    by_country = diff.groupby(diff.index.str.split("_").str[0]).mean()
    return analysis.paired(diff) | {"country_level": analysis.paired(by_country)}


def rule_summary(wide):
    out = {}
    for rule in wide.columns:
        a, b = change(wide[rule], wide["best"]), change(wide[rule], wide["top10"])
        out[rule] = {"vs_best_mean_pct": float(a.mean()), "vs_best_series_better": int((a < 0).sum()),
                     "vs_top10_mean_pct": float(b.mean()), "vs_top10_series_better": int((b < 0).sum()),
                     "n_series": int(len(wide))}
    return out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def store(section, content):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "ext_statistics.json"
    st = json.loads(path.read_text()) if path.exists() else {}
    st[section] = clean(content)
    path.write_text(json.dumps(st, indent=1))


def table(df, name):
    TABLES.mkdir(exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6g")


def figure(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def row(hyp, learner, h, **extra):
    c = h.get("country_level", {})
    return dict(hypothesis=hyp, learner=learner, **extra, n=h["n"], mean=h["mean"], ci_low=h["ci_low"],
                ci_high=h["ci_high"], n_positive=h["n_positive"], n_negative=h["n_negative"], p=h["p"],
                p_holm=h.get("p_holm", ""), rank_biserial=h["rank_biserial"],
                country_mean=c.get("mean", ""), country_p=c.get("p", ""))


# ---------------------------------------------------------------- E1: new countries (C1-C5)

def section_new(workers):
    require("new", NEW_TASKS, "lgb")
    out, rows, rule_rows, series_rows = {}, [], [], []
    for learner in ("lgb", "elm"):
        if missing("new", NEW_TASKS, learner):
            out[learner] = "not run: error tables incomplete"
            continue
        raw = replay_all("new", NEW_TASKS, learner, workers)
        raw.to_csv(RESULTS / f"ext_raw_new_{learner}.csv.gz", index=False)
        h = analysis.hypotheses(raw, learner, YEARS)
        rules = rule_errors("new", NEW_TASKS, learner, YEARS, workers)
        check = check_alignment(raw, rules)
        wide = per_series_rules(rules)

        T = analysis.per_series(raw, learner, 50, YEARS)
        base = T[("P2", "RS")]
        spread = pd.Series(h["H1"]["protocol_spread_pct"]) - pd.Series(h["H1"]["optimizer_spread_pct"])
        diffs = {"C1": spread, "C2": change(T[("P1", "RS")], base),
                 "C4": change(wide[MBES], wide["best"]), "C5": change(wide[MBES], wide["top10"])}
        fam = {k: with_country(v) for k, v in diffs.items()}
        for k, p in zip(fam, analysis.holm([fam[k]["p"] for k in fam])):
            fam[k]["p_holm"] = p
        fam["C1"]["supported"] = fam["C1"]["mean"] > 0 and fam["C1"]["p_holm"] < 0.05
        fam["C2"]["supported"] = fam["C2"]["mean"] > 0 and fam["C2"]["p_holm"] < 0.05
        fam["C4"]["supported"] = fam["C4"]["mean"] < 0 and fam["C4"]["p_holm"] < 0.05
        fam["C5"]["direction_if_significant"] = (None if fam["C5"]["p_holm"] >= 0.05 else
                                                 "MBES lower" if fam["C5"]["mean"] < 0 else "top10 lower")
        fam["C1"]["mean_protocol_spread_pct"] = h["H1"]["mean_protocol_spread_pct"]
        fam["C1"]["mean_optimizer_spread_pct"] = h["H1"]["mean_optimizer_spread_pct"]

        c3 = {o: dict(h["H2"][o]) | {"country_level": with_country(change(T[("P2", o)], base))["country_level"]}
              for o in analysis.OPTS[1:]}
        supported = not any(v["p_holm"] < 0.05 and v["mean"] < 0 for v in c3.values())

        target = wide.index.str.split("_").str[1]
        out[learner] = {
            "role": "primary" if learner == "lgb" else "secondary replication",
            "C1": fam["C1"], "C2": fam["C2"], "C3": {"supported": supported, "optimizers": c3},
            "C4": fam["C4"], "C5": fam["C5"],
            "rules_descriptive": rule_summary(wide),
            "exploratory_by_target": {t: {"C4_mean_pct": float(diffs["C4"][target == t].mean()),
                                          "C5_mean_pct": float(diffs["C5"][target == t].mean()),
                                          "C1_mean_points": float(diffs["C1"][target == t].mean()),
                                          "C2_mean_pct": float(diffs["C2"][target == t].mean())}
                                      for t in data.TARGETS},
            "descriptive_H3": h["H3"], "descriptive_protocols_vs_P2": h["protocols_vs_P2"],
            "alignment_check_max_rel_diff": check}
        rows += [row(k, learner, fam[k]) for k in ("C1", "C2", "C4", "C5")]
        rows += [row("C3", learner, c3[o], optimizer=o) for o in c3]
        rule_rows += [dict(learner=learner, rule=r, **v) for r, v in out[learner]["rules_descriptive"].items()]
        for t in wide.index:
            series_rows.append(dict(learner=learner, task=t, protocol_spread_pct=h["H1"]["protocol_spread_pct"][t],
                                    optimizer_spread_pct=h["H1"]["optimizer_spread_pct"][t],
                                    P1_vs_P2_pct=diffs["C2"][t], mbes_vs_best_pct=diffs["C4"][t],
                                    mbes_vs_top10_pct=diffs["C5"][t], nrmse_best=wide.loc[t, "best"],
                                    nrmse_top10=wide.loc[t, "top10"], nrmse_mbes=wide.loc[t, MBES]))
    table(pd.DataFrame(rows), "ext_new_hypotheses")
    table(pd.DataFrame(rule_rows), "ext_new_rules")
    series = pd.DataFrame(series_rows)
    table(series, "ext_new_by_series")

    s = series[series.learner == "lgb"].set_index("task")
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.bar(x - 0.2, s.mbes_vs_best_pct, 0.4, color=BLUE, label="against the single best")
    ax.bar(x + 0.2, s.mbes_vs_top10_pct, 0.4, color=ORANGE, hatch="///", edgecolor="white",
           label="against the top-10 average")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x, [t.replace("_", " ") for t in s.index], rotation=90)
    ax.set_ylabel("change in test nRMSE of MBES (%)")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure(fig, "ext_new_mbes")
    store("new", out)


# ---------------------------------------------------------------- E2: window length (W1)

def window_cell(z, year):
    """Predicted (validation year only) and observed (test year) penalty of short windows."""
    Pv, yv, tv = validation(z, year)
    month = sel.month_of(tv)
    E2 = (Pv.astype(np.float64) - yv) ** 2
    S = np.stack([E2[:, month == m].sum(1) for m in range(12)], axis=1)
    n = np.array([(month == m).sum() for m in range(12)], float)
    assert (n > 0).all()
    rmse_h = np.sqrt(S / n)
    test = z[f"rmse_{year}_test"]
    total = S.sum(1)
    full = int(np.argmin(total / n.sum()))
    p2 = int(np.argmin(z[f"rmse_{year}_P2"]))
    assert abs(test[full] / test[p2] - 1) < 1e-3, "12-month window does not reproduce P2"
    loo = [int(np.argmin((total - S[:, h]) / (n.sum() - n[h]))) for h in range(12)]
    out = []
    for length in (2, 3, 6):
        pred, obs = [], []
        for start in range(0, 12, length):
            W = np.arange(start, start + length)
            pick = int(np.argmin(S[:, W].sum(1) / n[W].sum()))
            pred.append(np.mean([rmse_h[pick, h] / rmse_h[loo[h], h] - 1 for h in range(12) if h not in W]))
            obs.append(test[pick] / test[full] - 1)
        out.append(dict(months=length, predicted_pct=100 * float(np.mean(pred)),
                        observed_pct=100 * float(np.mean(obs))))
    return out


def section_window(workers):
    require("new", NEW_TASKS, "lgb")
    require("original", ORIGINAL, "lgb")
    rows = []
    for which, tasks, kind, years in (("new", NEW_TASKS, "new", YEARS), ("original", ORIGINAL, "original", [2019])):
        for task in tasks:
            z = np.load(CACHES[kind] / f"{task}_lgb.npz")
            for year in years:
                rows += [dict(set=which, task=task, year=year, **r) for r in window_cell(z, year)]
    w = pd.DataFrame(rows).groupby(["set", "task", "months"])[["predicted_pct", "observed_pct"]].mean().reset_index()
    table(w, "ext_window")

    out = {"note": "Original series: test year 2019 only (2017 validation forecasts were not stored); "
                   "descriptive, their results had been seen."}
    for which in ("new", "original"):
        block = {}
        for length in (2, 3, 6):
            g = w[(w.set == which) & (w.months == length)]
            rho, p = spearmanr(g.predicted_pct, g.observed_pct)
            block[str(length)] = {"n": len(g), "spearman": rho, "p": p,
                                  "mean_predicted_pct": g.predicted_pct.mean(),
                                  "mean_observed_pct": g.observed_pct.mean(),
                                  "series_with_positive_observed": int((g.observed_pct > 0).sum())}
        out[which] = block
    h = out["new"]["2"]
    out["W1"] = dict(h, supported=bool(h["spearman"] > 0 and h["p"] < 0.05))
    out["exploratory_note"] = "Lengths 3 and 6 months are exploratory; W1 concerns two months."

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    g = w[w.months == 2]
    a, b = g[g.set == "new"], g[g.set == "original"]
    ax.scatter(a.predicted_pct, a.observed_pct, s=18, color=BLUE, label="new series")
    ax.scatter(b.predicted_pct, b.observed_pct, s=18, facecolor="none", edgecolor=ORANGE,
               label="original series")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xlabel("penalty predicted from the validation year (%)")
    ax.set_ylabel("penalty observed on the test year (%)")
    ax.legend()
    figure(fig, "ext_window")
    store("window", out)


# ---------------------------------------------------------------- E3: reserve (S1, S2)

STRATEGIES = {"P1 best": "p1-best", "P2 best": "best", "P2 top10": "top10", "P2 MBES": MBES}


def reserve_country(kind, country, year):
    """95th-percentile reserve of the net-load error for each strategy, averaged over draws."""
    series = {}
    for target in data.TARGETS:
        task = f"{country}_{target}"
        z = np.load(CACHES[kind] / f"{task}_lgb.npz")
        s = np.load(_select((CACHES[kind], task, "lgb", year)))
        series[target] = dict(P=z[f"pred_{year}"], y=z[f"y_{year}"], t=z[f"time_{year}"],
                              level=float(z[f"level_{year}"]), ids=s["ids"], W=s["weights"],
                              names=[str(v) for v in s["names"]])
    common = series["load"]["t"]
    for target in ("solar", "wind"):
        common = np.intersect1d(common, series[target]["t"])
    for v in series.values():
        v["cols"] = np.searchsorted(v["t"], common)
    sign = {"load": 1.0, "solar": -1.0, "wind": -1.0}
    actual = sum(sign[k] * v["y"][v["cols"]] for k, v in series.items())
    level = series["load"]["level"]
    pred = {k: v["P"][:, v["cols"]].astype(np.float64) for k, v in series.items()}
    out = []
    for label, rule in STRATEGIES.items():
        up, down = [], []
        for seed in range(SEEDS):
            forecast = 0.0
            for k, v in series.items():
                w = v["W"][seed, v["names"].index(rule)]
                used = np.flatnonzero(w)
                forecast = forecast + sign[k] * (w[used] @ pred[k][v["ids"][seed][used]])
            e = actual - forecast
            up.append(np.percentile(np.maximum(e, 0), 95))
            down.append(np.percentile(np.maximum(-e, 0), 95))
        u, d = float(np.mean(up)), float(np.mean(down))
        out.append(dict(country=country, year=year, strategy=label, hours=len(common),
                        up_pct=100 * u / level, down_pct=100 * d / level,
                        total_pct=100 * (u + d) / level, total_mw=u + d))
    return out


def _reserve(job):
    cache, kind, country, year = job
    CACHES[kind] = cache
    return reserve_country(kind, country, year)


def section_reserve(workers):
    require("new", NEW_TASKS, "lgb")
    require("original", ORIGINAL, "lgb")
    new_c = sorted({t.split("_")[0] for t in NEW_TASKS})
    old_c = sorted({t.split("_")[0] for t in ORIGINAL})
    jobs = [(CACHES["new"], "new", c, y) for c in new_c for y in YEARS]
    jobs += [(CACHES["original"], "original", c, 2019) for c in old_c]
    pool_map(_select, [(c[0], f"{c[2]}_{t}", "lgb", c[3]) for c in jobs for t in data.TARGETS], workers)
    rows = []
    for (cache, kind, country, year), res in zip(jobs, pool_map(_reserve, jobs, workers)):
        rows += [dict(set=kind, **r) for r in res]
    r = pd.DataFrame(rows)
    table(r, "ext_reserve_by_year")
    cols = ["up_pct", "down_pct", "total_pct", "total_mw"]
    c = r.groupby(["set", "country", "strategy"])[cols].mean().reset_index()
    table(c, "ext_reserve")

    out = {"learner": "LightGBM", "unit": "differences in total reserve, percentage points of mean load",
           "mean_load_definition": "mean load before the test year",
           "note": "Original countries: test year 2019 only for every strategy, because the month-split "
                   "validation forecasts for 2018 were not stored; descriptive only. No multiplicity "
                   "correction was pre-specified for S1 and S2."}
    for which in ("new", "original"):
        wide = c[c.set == which].pivot(index="country", columns="strategy", values="total_pct")
        comps = {"P1_minus_P2": ("P1 best", "P2 best"), "MBES_minus_P2best": ("P2 MBES", "P2 best"),
                 "top10_minus_P2best": ("P2 top10", "P2 best"), "MBES_minus_top10": ("P2 MBES", "P2 top10")}
        block = {"mean_total_pct": wide.mean().to_dict()}
        for name, (a, b) in comps.items():
            block[name] = analysis.paired(wide[a] - wide[b]) | {
                "mean_relative_change_pct": float(change(wide[a], wide[b]).mean())}
        out[which] = block
    s1, s2 = out["new"]["P1_minus_P2"], out["new"]["MBES_minus_P2best"]
    out["S1"] = dict(s1, supported=bool(s1["mean"] > 0 and s1["p"] < 0.05))
    out["S2"] = dict(s2, supported=bool(s2["mean"] < 0 and s2["p"] < 0.05))

    wide = c.pivot(index="country", columns="strategy", values="total_pct").loc[new_c + old_c]
    x = np.arange(len(wide))
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for i, (label, colour, hatch) in enumerate((("P1 best", ORANGE, "///"), ("P2 top10", BLUE, ""),
                                                ("P2 MBES", VIOLET, "..."))):
        ax.bar(x + 0.27 * (i - 1), change(wide[label], wide["P2 best"]), 0.27, color=colour, hatch=hatch,
               edgecolor="white", label=label)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(len(new_c) - 0.5, color=GREY, lw=0.6, ls=":")
    ax.set_xticks(x, wide.index)
    ax.set_ylabel("reserve against P2 best (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure(fig, "ext_reserve")
    store("reserve", out)


# ---------------------------------------------------------------- E4 and E5 (M1, M2, D1-D3)

def main_study_rs(learner):
    """Test nRMSE of the main study (random search, P2, 50 evaluations) by series."""
    raw = pd.read_csv(ROOT / "results" / "raw_results.csv.gz")
    x = raw[(raw.learner == learner) & (raw.budget == 50) & (raw.optimizer == "RS") &
            (raw.protocol == "P2") & raw.year.isin(YEARS)]
    return x.groupby(["task", "year"]).test.mean().groupby("task").mean()


def protocol_tests(h, names):
    """Spread test and P1-against-P2 test from analysis.hypotheses, with raw p values."""
    a = dict(h["H1"]["test"], mean_protocol_spread_pct=h["H1"]["mean_protocol_spread_pct"],
             mean_optimizer_spread_pct=h["H1"]["mean_optimizer_spread_pct"])
    b = {k: v for k, v in h["protocols_vs_P2"]["P1"].items() if k != "p_holm"}
    a["supported"] = a["mean"] > 0 and a["p"] < 0.05
    b["supported"] = b["mean"] > 0 and b["p"] < 0.05
    return {names[0]: a, names[1]: b}


def replayed(kind, learner, workers):
    raw = replay_all(kind, ORIGINAL, learner, workers)
    raw.to_csv(RESULTS / f"ext_raw_{kind}_{learner}.csv.gz", index=False)
    h = analysis.hypotheses(raw, learner, YEARS)
    rules = rule_errors(kind, ORIGINAL, learner, YEARS, workers)
    check = check_alignment(raw, rules)
    wide = per_series_rules(rules)
    ours = raw[(raw.budget == 50) & (raw.optimizer == "RS") & (raw.protocol == "P2")]
    ours = ours.groupby(["task", "year"]).test.mean().groupby("task").mean()
    return h, ours, rule_summary(wide), check


def against(ours, ref):
    d = change(ours, ref.reindex(ours.index))
    target = d.index.str.split("_").str[1]
    return {"mean_change_pct": d.mean(), "series_better": int((d < 0).sum()), "n": len(d),
            "by_target_pct": {t: d[target == t].mean() for t in data.TARGETS},
            "by_series_pct": d.to_dict()}


def series_table(results):
    rows = []
    for learner, (h, ours) in results.items():
        for t in ours.index:
            rows.append(dict(learner=learner, task=t, nrmse_P2_rs50=ours[t],
                             protocol_spread_pct=h["H1"]["protocol_spread_pct"][t],
                             optimizer_spread_pct=h["H1"]["optimizer_spread_pct"][t]))
    return pd.DataFrame(rows)


def section_weather(workers):
    require("weather", ORIGINAL, "lgb")
    out = {"note": "Weather values are reanalysis of what happened: accuracy is an upper bound. "
                   "No multiplicity correction was pre-specified for M1 and M2."}
    keep, rows = {}, []
    for learner in ("lgb", "elm"):
        if missing("weather", ORIGINAL, learner):
            out[learner] = "not run: error tables incomplete"
            continue
        h, ours, rules, check = replayed("weather", learner, workers)
        keep[learner] = (h, ours)
        tests = protocol_tests(h, ("M1", "M2"))
        block = {"accuracy_vs_no_weather_descriptive": against(ours, main_study_rs(learner)),
                 "descriptive_optimizers_vs_rs": h["H2"], "descriptive_protocols_vs_P2": h["protocols_vs_P2"],
                 "exploratory_rules": rules, "alignment_check_max_rel_diff": check}
        block |= tests if learner == "lgb" else {"descriptive_" + k: v for k, v in tests.items()}
        out[learner] = block
        rows += [row(k if learner == "lgb" else f"{k} (descriptive)", learner, v) for k, v in tests.items()]
    table(pd.DataFrame(rows), "ext_weather_hypotheses")
    table(series_table(keep), "ext_weather_by_series")
    store("weather", out)


def section_deep(workers):
    import ext_deep  # noqa: F401  (registers the deep grid in grid.AXES; imports torch)
    require("deep", ORIGINAL, "deep")
    h, ours, rules, check = replayed("deep", "deep", workers)
    tests = protocol_tests(h, ("D1", "D2"))
    supported = not any(v["p_holm"] < 0.05 and v["mean"] < 0 for v in h["H2"].values())
    out = {"configurations": int(np.prod(grid.shape("deep"))), **tests,
           "D3": {"supported": supported, "optimizers": h["H2"]},
           "accuracy_vs_lightgbm_descriptive": against(ours, main_study_rs("lgb")),
           "accuracy_vs_elm_descriptive": against(ours, main_study_rs("elm")),
           "descriptive_H3": h["H3"], "descriptive_protocols_vs_P2": h["protocols_vs_P2"],
           "exploratory_rules": rules, "alignment_check_max_rel_diff": check,
           "note": "No multiplicity correction was pre-specified across D1 and D2."}
    rows = [row(k, "deep", v) for k, v in tests.items()]
    rows += [row("D3", "deep", v, optimizer=o) for o, v in h["H2"].items()]
    table(pd.DataFrame(rows), "ext_deep_hypotheses")
    table(series_table({"deep": (h, ours)}), "ext_deep_by_series")
    store("deep", out)


SECTIONS = {"new": section_new, "window": section_window, "reserve": section_reserve,
            "weather": section_weather, "deep": section_deep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=[*SECTIONS, "all"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for name in SECTIONS if a.section == "all" else [a.section]:
        try:
            SECTIONS[name](a.workers)
            print(f"section {name}: done", flush=True)
        except FileNotFoundError as e:
            if a.section != "all":
                raise SystemExit(f"section {name}: {e}")
            print(f"section {name}: skipped ({e})", flush=True)


if __name__ == "__main__":
    main()
