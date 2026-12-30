"""Pre-specified statistics. Writes statistics.json, metrics.json and CSV tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, TABLES = ROOT / "results", ROOT / "tables"
OPTS = ["RS", "TPE", "PSO", "GA", "DE", "GWO", "WOA"]
PROTOS = ["P1", "P2", "P3", "P4"]


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired(diff, seed=0) -> dict:
    """Wilcoxon signed-rank on per-series differences, with effect size and bootstrap CI."""
    d = np.asarray(diff, float)
    boot = np.random.default_rng(seed).choice(d, (20000, len(d))).mean(1)
    out = dict(n=int(len(d)), mean=float(d.mean()), median=float(np.median(d)),
               ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
               n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()))
    nz = d[d != 0]
    if len(nz) == 0:
        return out | dict(p=1.0, rank_biserial=0.0)
    r = rankdata(np.abs(nz))
    out["p"] = float(wilcoxon(d, zero_method="wilcox").pvalue)
    out["rank_biserial"] = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    return out


def per_series(raw, learner, budget, years, col="test"):
    """series x (protocol, optimizer): mean over seeds, then over years."""
    x = raw[(raw.learner == learner) & (raw.budget == budget) & raw.year.isin(years)]
    cell = x.groupby(["task", "year", "protocol", "optimizer"])[col].mean()
    return cell.groupby(["task", "protocol", "optimizer"]).mean().unstack(["protocol", "optimizer"])


def hypotheses(raw, learner, years, budget=50) -> dict:
    T = per_series(raw, learner, budget, years, "test")
    V = per_series(raw, learner, budget, years, "val")
    base = T[("P2", "RS")]
    prot = 100 * (T.xs("RS", axis=1, level=1)[PROTOS].max(1) - T.xs("RS", axis=1, level=1)[PROTOS].min(1)) / base
    temporal = T.xs("RS", axis=1, level=1)[["P1", "P2", "P3"]]
    prot_t = 100 * (temporal.max(1) - temporal.min(1)) / base
    opti = 100 * (T["P2"][OPTS].max(1) - T["P2"][OPTS].min(1)) / base
    out = {"H1": {"protocol_spread_pct": prot.to_dict(), "optimizer_spread_pct": opti.to_dict(),
                  "mean_protocol_spread_pct": float(prot.mean()),
                  "mean_optimizer_spread_pct": float(opti.mean()),
                  "test": paired(prot - opti),
                  "temporal_only_mean_spread_pct": float(prot_t.mean()),
                  "temporal_only_test": paired(prot_t - opti)}}

    h2, ps = {}, []
    for o in OPTS[1:]:
        d = 100 * (T[("P2", o)] - base) / base          # negative = better than RS
        h2[o] = paired(d)
        ps.append(h2[o]["p"])
    for o, p in zip(OPTS[1:], holm(ps)):
        h2[o]["p_holm"] = p
    out["H2"] = h2

    gv = pd.DataFrame({o: 100 * (V[("P2", "RS")] - V[("P2", o)]) / V[("P2", "RS")] for o in OPTS[1:]})
    gt = pd.DataFrame({o: 100 * (base - T[("P2", o)]) / base for o in OPTS[1:]})
    out["H3"] = {"gain_val_pct": gv.mean().to_dict(), "gain_test_pct": gt.mean().to_dict(),
                 "mean_gain_val_pct": float(gv.mean(axis=1).mean()),
                 "mean_gain_test_pct": float(gt.mean(axis=1).mean()),
                 "test": paired(gt.mean(axis=1) - gv.mean(axis=1))}

    p, ps = {}, []
    for q in ["P1", "P3", "P4"]:
        d = 100 * (T[(q, "RS")] - base) / base           # negative = better than P2
        p[q] = paired(d)
        ps.append(p[q]["p"])
    for q, pv in zip(["P1", "P3", "P4"], holm(ps)):
        p[q]["p_holm"] = pv
    out["protocols_vs_P2"] = p
    return out


def variance_shares(raw, learner, years) -> dict:
    """Balanced three-way decomposition of test error inside each series-year cell."""
    x = raw[(raw.learner == learner) & (raw.budget == 50) & raw.year.isin(years)]
    shares = []
    for _, g in x.groupby(["task", "year"]):
        a = g.pivot_table(index=["protocol", "optimizer", "seed"], values="test")["test"]
        cube = a.to_numpy().reshape(len(PROTOS), len(OPTS), -1)
        mean = cube.mean()
        total = ((cube - mean) ** 2).sum()
        n = cube.shape[2]
        sp = len(OPTS) * n * ((cube.mean((1, 2)) - mean) ** 2).sum()
        so = len(PROTOS) * n * ((cube.mean((0, 2)) - mean) ** 2).sum()
        cells = n * ((cube.mean(2) - mean) ** 2).sum()
        shares.append([sp / total, so / total, (cells - sp - so) / total, (total - cells) / total])
    m = np.mean(shares, 0)
    return dict(zip(["protocol", "optimizer", "interaction", "seed"], map(float, m)))


def budget_effect(raw, learner, years) -> dict:
    out = {}
    base = {c: per_series(raw, learner, 20, years, c)["P2"] for c in ("val", "test")}
    for b in (20, 50, 100):
        for c in ("val", "test"):
            cur = per_series(raw, learner, b, years, c)["P2"]
            gain = 100 * (base[c] - cur) / base[c]
            out[f"{c}_{b}"] = float(gain.mean().mean())
            out[f"{c}_{b}_by_optimizer"] = gain.mean().to_dict()
    return out


def robustness(raw, learner, years) -> dict:
    """Added after the first results: how much do the spreads depend on parts of the design?"""
    T = per_series(raw, learner, 50, years)
    base = T[("P2", "RS")]
    rs = T.xs("RS", axis=1, level=1)
    spread = lambda f: 100 * (f.max(axis=1) - f.min(axis=1)) / base
    opti = spread(T["P2"][OPTS])
    variants = {"all_protocols": spread(rs[PROTOS]), "without_P1": spread(rs[["P2", "P3", "P4"]]),
                "P2_vs_P3_only": spread(rs[["P2", "P3"]])}
    out = {k: {"mean_pct": float(v.mean()), "median_pct": float(v.median()), "test": paired(v - opti)}
           for k, v in variants.items()}
    out["optimizer"] = {"mean_pct": float(opti.mean()), "median_pct": float(opti.median())}
    prot = variants["all_protocols"]
    target = prot.index.str.split("_").str[1]
    out["by_target"] = {t: {"protocol_pct": float(prot[target == t].mean()),
                            "optimizer_pct": float(opti[target == t].mean()),
                            "n_protocol_larger": int((prot[target == t] > opti[target == t]).sum())}
                        for t in data.TARGETS}
    loo = {t: (float(prot.drop(t).mean()), float(opti.drop(t).mean())) for t in prot.index}
    out["leave_one_series_out"] = loo
    out["loo_min_ratio"] = float(min(a / b for a, b in loo.values()))
    out["loo_max_ratio"] = float(max(a / b for a, b in loo.values()))
    country = prot.index.str.split("_").str[0]
    out["by_country"] = {c: {"protocol_pct": float(prot[country == c].mean()),
                             "optimizer_pct": float(opti[country == c].mean())} for c in data.COUNTRIES}
    return out


def main():
    raw = pd.read_csv(RESULTS / "raw_results.csv.gz")
    summ = pd.read_csv(RESULTS / "tables_summary.csv")
    base = pd.read_csv(RESULTS / "baselines.csv")
    nores = pd.read_csv(RESULTS / "no_restart.csv")
    TABLES.mkdir(exist_ok=True)
    prim = list(data.PRIMARY_YEARS)
    st = {"primary_lgb": hypotheses(raw, "lgb", prim),
          "replication_elm": hypotheses(raw, "elm", prim),
          "stress2020_lgb": hypotheses(raw, "lgb", [2020]),
          "stress2020_elm": hypotheses(raw, "elm", [2020]),
          "variance_shares": {f"{l}_{k}": variance_shares(raw, l, y) for l in ("lgb", "elm")
                              for k, y in (("primary", prim), ("2020", [2020]))},
          "budget": {l: budget_effect(raw, l, prim) for l in ("lgb", "elm")}}
    st["robustness"] = {l: robustness(raw, l, prim) for l in ("lgb", "elm")}
    for b in (20, 100):
        st[f"budget{b}_lgb"] = hypotheses(raw, "lgb", prim, budget=b)
    for y in prim:
        st[f"year{y}_lgb"] = hypotheses(raw, "lgb", [y])

    # exhaustive search, rank agreement, top-k ensemble, restarts, seeds
    s = summ[summ.year.isin(prim)].copy()
    ex = {}
    for l in ("lgb", "elm"):
        g = s[s.learner == l]
        per = g.groupby(["task", "protocol"])[["spearman", "exhaustive_test", "oracle_test",
                                               "exhaustive_ens_test", "median_test"]].mean()
        gap = 100 * (per.exhaustive_test - per.oracle_test) / per.oracle_test
        ex[l] = {"spearman": per.spearman.groupby("protocol").mean().to_dict(),
                 "selection_gap_pct": gap.groupby("protocol").mean().to_dict()}
        r = raw[(raw.learner == l) & raw.year.isin(prim) & (raw.budget == 50) & (raw.optimizer == "RS")]
        m = r.groupby(["task", "year", "protocol", "seed"])[["test", "ens_test"]].mean()
        m = m.groupby(["task", "protocol"]).mean()
        ex[l]["ensemble"] = {p: paired(100 * (m.xs(p, level=1).ens_test - m.xs(p, level=1).test)
                                       / m.xs(p, level=1).test) for p in PROTOS}
        ex[l]["seed_cv_pct"] = float(100 * (r.groupby(["task", "year", "protocol"]).test.std()
                                            / r.groupby(["task", "year", "protocol"]).test.mean()).mean())
        allm = raw[(raw.learner == l) & raw.year.isin(prim) & (raw.budget == 50) & (raw.protocol == "P2")
                   & raw.optimizer.isin(["PSO", "GA", "DE", "GWO", "WOA"])]
        a = allm.groupby(["task", "optimizer"]).test.mean()
        b = nores[(nores.learner == l) & nores.year.isin(prim)].groupby(["task", "optimizer"]).test.mean()
        used = nores[nores.learner == l].groupby("optimizer").used.mean()
        ex[l]["no_restart"] = {"used_of_50": used.to_dict(),
                               "test_change_pct": (100 * (b - a) / a).groupby("optimizer").mean().to_dict()}
        # exhaustive search against random search with 50 evaluations (negative = exhaustive better)
        full = g.groupby(["task", "protocol"]).exhaustive_test.mean()
        rs50 = r.groupby(["task", "year", "protocol", "seed"]).test.mean().groupby(["task", "protocol"]).mean()
        d = 100 * (full - rs50) / rs50
        ex[l]["exhaustive_vs_rs50"] = {p: paired(d.xs(p, level=1)) for p in PROTOS}
    st["exhaustive"] = ex
    (RESULTS / "statistics.json").write_text(json.dumps(st, indent=1))

    # accuracy table: reference models and tuned models (random search, P2 and P3, budget 50)
    bm = base.groupby(["task", "year", "model"])[["rmse", "mae"]].mean()
    for l, name in (("lgb", "LightGBM"), ("elm", "ELM")):
        r = raw[(raw.learner == l) & (raw.budget == 50) & (raw.optimizer == "RS")]
        for p in ("P2", "P3"):
            t = r[r.protocol == p].groupby(["task", "year"])[["test", "test_mae"]].mean()
            t.columns = ["rmse", "mae"]
            t["model"] = f"{name}-tuned-{p}"
            bm = pd.concat([bm, t.set_index("model", append=True)])
    acc = bm.reset_index()
    acc.to_csv(TABLES / "accuracy_by_series_year.csv", index=False)
    a = acc[acc.year.isin(prim)].groupby(["model", "task"])[["rmse", "mae"]].mean()
    a.rmse.unstack("task").to_csv(TABLES / "nrmse_by_series.csv")
    a["target"] = a.index.get_level_values("task").str.split("_").str[1]
    by_target = a.groupby(["model", "target"])[["rmse", "mae"]].mean()
    by_target.to_csv(TABLES / "accuracy_by_target.csv")
    metrics = {f"{m}|{t}": {"nrmse": float(v.rmse), "nmae": float(v.mae)}
               for (m, t), v in by_target.iterrows()}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1))

    T = per_series(raw, "lgb", 50, prim)
    T.xs("RS", axis=1, level=1).to_csv(TABLES / "protocols_by_series_lgb.csv")
    T["P2"].to_csv(TABLES / "optimizers_by_series_lgb.csv")
    print(json.dumps({k: st["primary_lgb"][k] for k in ("H2", "H3", "protocols_vs_P2")}, indent=1))
    h1 = st["primary_lgb"]["H1"]
    print(h1["mean_protocol_spread_pct"], h1["mean_optimizer_spread_pct"], h1["test"],
          h1["temporal_only_mean_spread_pct"], h1["temporal_only_test"])
    print(st["variance_shares"])


if __name__ == "__main__":
    main()
