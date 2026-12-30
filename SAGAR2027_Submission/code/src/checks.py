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
    (RESULTS / "review_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
