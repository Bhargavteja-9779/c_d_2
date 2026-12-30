"""Follow-up ablation (added after the first results): validation window length and season.

For test years 2019 and 2020 the full-year hold-out model (fitted before year v = Y-1) has
saved predictions for every hour of v, because it is also the test model of year v. Any
sub-window of v can therefore serve as the validation set without new training, with the
training cut held fixed. Selection is exhaustive over the whole grid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402
from analysis import paired  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def main():
    rows = []
    for learner in ("lgb", "elm"):
        for task in data.TASKS:
            z = np.load(grid.CACHE / f"{task}_{learner}.npz")
            for year in (2019, 2020):
                v = year - 1
                month = pd.to_datetime(z[f"time_{v}"].astype("datetime64[h]")).month.to_numpy()
                err2 = (z[f"pred_{v}"].astype(np.float64) - z[f"y_{v}"]) ** 2
                test = z[f"rmse_{year}_test"]
                level = float(z[f"level_{v}"])  # mean before v: does not change the ranking
                for length in (2, 3, 6, 12):
                    for start in range(1, 13, length):
                        m = (month >= start) & (month < start + length)
                        score = np.sqrt(err2[:, m].mean(1)) / level
                        pick = int(np.argmin(score))
                        if length == 12:   # sanity check: the 12-month window is protocol P2
                            p2 = int(np.argmin(z[f"rmse_{year}_P2"]))
                            assert abs(test[pick] - test[p2]) < 1e-6 * test[p2], (task, year, learner)
                        rows.append(dict(task=task, learner=learner, year=year, months=length,
                                         start=start, test=float(test[pick])))
    w = pd.DataFrame(rows)
    full = w[w.months == 12].set_index(["task", "learner", "year"]).test
    w["penalty_pct"] = 100 * (w.test / full.reindex(pd.MultiIndex.from_frame(w[["task", "learner", "year"]])).to_numpy() - 1)
    w.to_csv(RESULTS / "windows.csv", index=False)
    out = {}
    for (learner, year), g in w.groupby(["learner", "year"]):
        by_len = g.groupby(["task", "months"]).penalty_pct.mean().unstack()
        by_start = g[g.months == 2].groupby("start").penalty_pct.median()
        out[f"{learner}_{year}"] = {
            "mean_penalty_by_months": {int(k): float(v) for k, v in by_len.mean().items()},
            "median_penalty_by_months": {int(k): float(v) for k, v in by_len.median().items()},
            "two_month_vs_full": paired(by_len[2]),
            "median_penalty_by_start_month_2m": {int(k): float(v) for k, v in by_start.items()},
        }
    (RESULTS / "windows.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v["mean_penalty_by_months"], v["median_penalty_by_months"],
                          v["two_month_vs_full"]["p"], v["median_penalty_by_start_month_2m"])
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
