"""Replay every optimiser on every error table; write one row per run to CSV."""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402
import optimizers as opt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
PROTOCOLS = ("P1", "P2", "P3", "P4")
BUDGETS = (20, 50, 100)
TOP_K = 10


def cell(job):
    """Replay one series-year-learner; the result is cached next to its error table."""
    task, learner, year, seeds = job
    done = grid.CACHE / f"replay_{task}_{learner}_{year}_{seeds}.pkl"
    if done.exists():
        return pickle.loads(done.read_bytes())
    out = replay_cell(task, learner, year, seeds)
    done.with_suffix(".tmp").write_bytes(pickle.dumps(out))
    done.with_suffix(".tmp").rename(done)
    return out


def replay_cell(task, learner, year, seeds):
    z = np.load(grid.CACHE / f"{task}_{learner}.npz")
    shp = grid.shape(learner)
    test = z[f"rmse_{year}_test"]
    test_mae = z[f"mae_{year}_test"]
    preds, y, level = z[f"pred_{year}"], z[f"y_{year}"], float(z[f"level_{year}"])
    flat = lambda idx: int(np.ravel_multi_index(idx, shp))

    def ensemble(order):
        return float(np.sqrt(np.mean((preds[order].mean(0) - y) ** 2)) / level)

    rows, extra, nores = [], [], []
    for proto in PROTOCOLS:
        val = z[f"rmse_{year}_{proto}"]
        cube = val.reshape(shp)
        best = int(np.argmin(val))
        from scipy.stats import spearmanr
        extra.append(dict(task=task, learner=learner, year=year, protocol=proto,
                          spearman=float(spearmanr(val, test)[0]),
                          exhaustive_val=float(val[best]), exhaustive_test=float(test[best]),
                          exhaustive_ens_test=ensemble(np.argsort(val)[:TOP_K]),
                          oracle_test=float(test.min()), median_test=float(np.median(test))))
        for name in opt.OPTIMIZERS:
            for seed in range(seeds):
                # RS and TPE do not depend on the budget: run once, read prefixes.
                if name in ("RS", "TPE"):
                    long = opt.run(name, cube, max(BUDGETS), seed)
                for b in BUDGETS:
                    order = long[:b] if name in ("RS", "TPE") else opt.run(name, cube, b, seed)
                    ids = np.array([flat(i) for i in order])
                    sel = ids[np.argmin(val[ids])]
                    row = dict(task=task, learner=learner, year=year, protocol=proto,
                               optimizer=name, budget=b, seed=seed, used=len(ids),
                               selected=int(sel), val=float(val[sel]), test=float(test[sel]),
                               test_mae=float(test_mae[sel]))
                    if b == 50:
                        row["ens_test"] = ensemble(ids[np.argsort(val[ids])][:TOP_K])
                    rows.append(row)
                if proto == "P2" and name not in ("RS", "TPE"):
                    # sensitivity: the same method without the restart rule
                    t = opt.Table(cube, 50, restart=False)
                    rng = np.random.default_rng([seed, 50, sorted(opt.OPTIMIZERS).index(name)])
                    try:
                        opt.OPTIMIZERS[name](t, rng)
                    except opt.BudgetSpent:
                        pass
                    ids = np.array([flat(i) for i in t.seen])
                    sel = ids[np.argmin(val[ids])]
                    nores.append(dict(task=task, learner=learner, year=year, optimizer=name,
                                      seed=seed, used=len(ids), val=float(val[sel]),
                                      test=float(test[sel])))
    return rows, extra, nores


def main(tasks=data.TASKS, years=data.TEST_YEARS, learners=("lgb", "elm"), seeds=50, workers=4):
    jobs = [(t, l, y, seeds) for t in tasks for l in learners for y in years]
    rows, extra, nores = [], [], []
    with Pool(workers) as pool:
        for i, (r, e, n) in enumerate(pool.imap_unordered(cell, jobs), 1):
            rows += r
            extra += e
            nores += n
            print(f"replayed {i}/{len(jobs)}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    key = ["task", "learner", "year"]
    pd.DataFrame(rows).sort_values(key + ["protocol", "optimizer", "budget", "seed"]).to_csv(
        RESULTS / "raw_results.csv.gz", index=False)
    pd.DataFrame(extra).sort_values(key + ["protocol"]).to_csv(RESULTS / "tables_summary.csv", index=False)
    pd.DataFrame(nores).sort_values(key + ["optimizer", "seed"]).to_csv(
        RESULTS / "no_restart.csv", index=False)


if __name__ == "__main__":
    main()
