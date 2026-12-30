"""Reviewer-driven robustness checks (exploratory). Writes results/review_checks.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402
from analysis import OPTS, PROTOS, paired  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def means(raw, learner, years, budget=50):
    x = raw[(raw.learner == learner) & (raw.budget == budget) & raw.year.isin(years)]
    c = x.groupby(["task", "year", "protocol", "optimizer"]).test.mean()
    return c.groupby(["task", "protocol", "optimizer"]).mean().unstack(["protocol", "optimizer"])


def spreads(T, protocol_algo="RS", opt_protocol="P2", tasks=None):
    base = T[("P2", "RS")]
    p = T.xs(protocol_algo, axis=1, level=1)[PROTOS]
    o = T[opt_protocol][OPTS]
    a = 100 * (p.max(axis=1) - p.min(axis=1)) / base
    b = 100 * (o.max(axis=1) - o.min(axis=1)) / base
    if tasks is not None:
        a, b = a[tasks], b[tasks]
    return a, b


def extra(raw, years):
    """Numbers asked for in a second review: gain over defaults, nMAE, medians, restart effect."""
    lgb = raw[(raw.learner == "lgb") & (raw.budget == 50) & raw.year.isin(years)]
    T = means(raw, "lgb", years)
    a, b = spreads(T)
    out = {"median_protocol_spread": float(a.median()), "median_optimizer_spread": float(b.median())}
    mae = means(raw.assign(test=raw.test_mae), "lgb", years)
    am, bm = spreads(mae)
    out["nmae"] = {"protocol": float(am.mean()), "optimizer": float(bm.mean()), "test": paired(am - bm),
                   "series_P1_worse_than_P2": int((mae[("P1", "RS")] > mae[("P2", "RS")]).sum())}
    out["series_P1_worse_than_P2"] = int((T[("P1", "RS")] > T[("P2", "RS")]).sum())
    base = pd.read_csv(RESULTS / "baselines.csv")
    base = base[(base.model == "lightgbm-default") & base.year.isin(years)].groupby("task").rmse.mean()
    for proto in ("P1", "P2"):
        g = 100 * (base - T[(proto, "RS")].reindex(base.index)) / base
        out[f"gain_over_default_{proto}"] = {"mean": float(g.mean()), "median": float(g.median())}
    nr = pd.read_csv(RESULTS / "no_restart.csv")
    nr = nr[(nr.learner == "lgb") & nr.year.isin(years)].groupby("optimizer").test.mean()
    with_restart = lgb[(lgb.protocol == "P2") & lgb.optimizer.isin(nr.index)].groupby("optimizer").test.mean()
    out["no_restart_max_change_pct"] = float((100 * (nr - with_restart) / with_restart).abs().max())
    ea, eb = spreads(means(raw, "elm", years), tasks=[t for t in data.TASKS if t != "FR_solar"])
    out["elm_without_FR_solar"] = {"protocol": float(ea.mean()), "optimizer": float(eb.mean())}
    return out


def main():
    raw = pd.read_csv(RESULTS / "raw_results.csv.gz")
    prim = list(data.PRIMARY_YEARS)
    out = {}
    for l in ("lgb", "elm"):
        T = means(raw, l, prim)
        res = {"protocol_spread_under_each_algorithm": {}, "optimizer_spread_under_each_protocol": {}}
        for o in OPTS:
            res["protocol_spread_under_each_algorithm"][o] = float(spreads(T, protocol_algo=o)[0].mean())
        for p in PROTOS:
            res["optimizer_spread_under_each_protocol"][p] = float(spreads(T, opt_protocol=p)[1].mean())
        for name, seeds in (("seeds_0_24", raw.seed < 25), ("seeds_25_49", raw.seed >= 25)):
            a, b = spreads(means(raw[seeds], l, prim))
            res[name] = {"protocol": float(a.mean()), "optimizer": float(b.mean()),
                         "p": paired(a - b)["p"]}
        a, b = spreads(T)
        country = a.index.str.split("_").str[0]
        res["countries_with_protocol_larger"] = int(sum(a[country == c].mean() > b[country == c].mean()
                                                        for c in data.COUNTRIES))
        out[l] = res
    a, b = spreads(means(raw, "lgb", [2020]), tasks=[t for t in data.TASKS if t != "FR_load"])
    out["stress2020_without_FR_load"] = {"protocol": float(a.mean()), "optimizer": float(b.mean())}
    night = {}
    for c in data.COUNTRIES:
        s, tz = data.load_series(f"{c}_solar")
        h = s.index.tz_convert(tz).hour
        for y in data.TEST_YEARS:
            m = ((h >= 23) | (h <= 2)) & (s.index.year == y)
            night[f"{c}_{y}"] = int((s[m] > 0.02 * s.max()).sum())
    out["night_solar_hours_above_2pct_of_max"] = night
    out["extra"] = extra(raw, prim)
    (RESULTS / "review_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
