"""Reference forecasters, fitted on all data before each test year."""
from __future__ import annotations

import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
MLP_SEEDS = 5
warnings.filterwarnings("ignore", message="Stochastic Optimizer")  # fixed epoch budgets


def mlp(alpha, epochs, seed):
    return MLPRegressor(hidden_layer_sizes=(64, 64), batch_size=256, alpha=alpha,
                        max_iter=epochs, random_state=seed)


def tune_mlp(X, y, idx, year):
    """Choose the L2 penalty and number of epochs on the P2 year (the year before testing)."""
    tr, va = idx < data.ts(year - 1), (idx >= data.ts(year - 1)) & (idx < data.ts(year))
    sc = StandardScaler().fit(X[tr])
    Ztr = np.clip(sc.transform(X[tr]), -grid.CLIP, grid.CLIP)
    Zva = np.clip(sc.transform(X[va]), -grid.CLIP, grid.CLIP)
    mu, sd = y[tr].mean(), y[tr].std()
    scores = {}
    for alpha in (1e-4, 1e-2, 1.0):
        for epochs in (5, 15, 40):
            m = mlp(alpha, epochs, 0).fit(Ztr, (y[tr] - mu) / sd)
            scores[(alpha, epochs)] = np.mean((m.predict(Zva) * sd + mu - y[va]) ** 2)
    return min(scores, key=scores.get)


def cell(job):
    task, years = job
    s, tz = data.load_series(task)
    X, y, idx, names = data.build_features(s, tz)
    col = {n: i for i, n in enumerate(names)}
    rows = []
    for year in years:
        tr = idx < data.ts(year)
        te = (idx >= data.ts(year)) & (idx < data.ts(year + 1))
        level = y[tr].mean()

        def add(model, pred, seed=0, secs=0.0):
            err = pred - y[te]
            rows.append(dict(task=task, year=year, model=model, seed=seed,
                             rmse=float(np.sqrt(np.mean(err ** 2)) / level),
                             mae=float(np.mean(np.abs(err)) / level), fit_seconds=secs))

        add("persistence-24h", X[te, col["lag24"]].astype(float))
        add("persistence-168h", X[te, col["lag168"]].astype(float))
        sc = StandardScaler().fit(X[tr])
        Ztr = np.clip(sc.transform(X[tr]), -grid.CLIP, grid.CLIP)
        Zte = np.clip(sc.transform(X[te]), -grid.CLIP, grid.CLIP)
        mu, sd = y[tr].mean(), y[tr].std()
        t = (y[tr] - mu) / sd
        t0 = time.time()
        r = Ridge(alpha=1.0).fit(Ztr, t)
        add("ridge", r.predict(Zte) * sd + mu, secs=time.time() - t0)
        t0 = time.time()
        booster = lgb.train({"objective": "regression", "num_threads": 1, "verbosity": -1, "seed": 0},
                            lgb.Dataset(X[tr], t), num_boost_round=100)
        add("lightgbm-default", booster.predict(X[te]) * sd + mu, secs=time.time() - t0)
        alpha, epochs = tune_mlp(X, y, idx, year)
        for seed in range(MLP_SEEDS):
            t0 = time.time()
            m = mlp(alpha, epochs, seed).fit(Ztr, t)
            add("mlp", m.predict(Zte) * sd + mu, seed, time.time() - t0)
    return rows


def main(tasks=data.TASKS, years=data.TEST_YEARS, workers=4):
    with Pool(workers) as pool:
        rows = [r for part in pool.map(cell, [(t, tuple(years)) for t in tasks]) for r in part]
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
