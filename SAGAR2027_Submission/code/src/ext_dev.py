"""Development of the selection rule: only the 12 series already studied (test years 2019, 2020)."""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import ext_select as sel  # noqa: E402
import grid  # noqa: E402
import optimizers as opt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
SEEDS = 50


def draws(learner: str) -> list[np.ndarray]:
    """The same random-search draws as the main study (first 50 of the budget-100 run)."""
    shp = grid.shape(learner)
    cube = np.zeros(shp)
    return [np.array([np.ravel_multi_index(i, shp) for i in opt.run("RS", cube, 100, s)[:50]])
            for s in range(SEEDS)]


def cell(job):
    task, learner, year = job
    z = np.load(grid.CACHE / f"{task}_{learner}.npz")
    res = sel.evaluate(z[f"pred_{year - 1}"], z[f"y_{year - 1}"], sel.month_of(z[f"time_{year - 1}"]),
                       z[f"pred_{year}"], z[f"y_{year}"], float(z[f"level_{year}"]), draws(learner))
    return [dict(task=task, learner=learner, year=year, rule=k, test=v) for k, v in res.items()]


if __name__ == "__main__":
    jobs = [(t, l, y) for l in ("lgb", "elm") for t in data.TASKS for y in (2019, 2020)]
    with Pool(4) as pool:
        rows = [r for out in pool.imap_unordered(cell, jobs) for r in out]
    df = pd.DataFrame(rows).sort_values(["learner", "task", "year", "rule"])
    df.to_csv(RESULTS / "ext_dev.csv", index=False)
    wide = df.pivot_table(index=["learner", "task", "year"], columns="rule", values="test")
    for ref in ("best", "top10"):
        change = 100 * (wide.div(wide[ref], axis=0) - 1)
        print(f"\nmean change against '{ref}' (%, negative = better)")
        t = change.groupby(level=["learner", "year"]).mean().T
        t["lgb_wins"] = (change.loc["lgb"] < 0).groupby(level="task").mean().gt(0.5).sum()
        print(t.round(3).to_string())
