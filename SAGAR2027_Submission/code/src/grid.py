"""Exhaustive error tables: every configuration on every split of every series."""
from __future__ import annotations

import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

CACHE = data.ROOT / "cache"

CLIP = 5.0  # standardised inputs are limited to +/- CLIP training standard deviations

# LightGBM grid: order of axes = (lr, leaves, min_data, feature_fraction, rounds)
LGB_AXES = {"learning_rate": [0.02, 0.05, 0.1, 0.2],
            "num_leaves": [7, 15, 31, 63],
            "min_data_in_leaf": [5, 20, 80, 320],
            "feature_fraction": [0.6, 1.0],
            "rounds": [25, 50, 100, 200, 400]}
# ELM grid: order of axes = (hidden, scale, ridge)
ELM_AXES = {"hidden": [50, 100, 200, 400, 800],
            "scale": [0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0],
            "ridge": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]}
AXES = {"lgb": LGB_AXES, "elm": ELM_AXES}


def shape(learner: str) -> tuple[int, ...]:
    return tuple(len(v) for v in AXES[learner].values())


class LGBFamily:
    """One booster per (lr, leaves, min_data, ff); rounds are read off its prefix."""

    def __init__(self, X, y, seed=0):
        self.X = X
        self.mu, self.sd = y.mean(), y.std()
        self.ds = lgb.Dataset(X, (y - self.mu) / self.sd, free_raw_data=False,
                              params={"feature_pre_filter": False, "verbosity": -1})
        self.ds.construct()
        self.seed = seed

    def predict_all(self, Xe):
        axes = list(LGB_AXES.values())
        rounds = axes[-1]
        out = np.empty((int(np.prod(shape("lgb"))), len(Xe)), np.float32)
        k = 0
        for lr, leaves, mdl, ff in itertools.product(*axes[:-1]):
            bst = lgb.train({"objective": "regression", "learning_rate": lr, "num_leaves": leaves,
                             "min_data_in_leaf": mdl, "feature_fraction": ff,
                             "feature_pre_filter": False, "num_threads": 1, "seed": self.seed,
                             "deterministic": True, "force_row_wise": True, "verbosity": -1},
                            self.ds, num_boost_round=rounds[-1])
            acc, prev = np.zeros(len(Xe)), 0
            for r in rounds:
                acc += bst.predict(Xe, start_iteration=prev, num_iteration=r - prev,
                                   raw_score=True, num_threads=1)
                prev = r
                out[k] = acc * self.sd + self.mu
                k += 1
        return out


class ELMFamily:
    """Random tanh layer + ridge output weights; all ridge values share one eigendecomposition."""

    def __init__(self, X, y, seed=0):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.mu, self.sd = y.mean(), y.std()
        self.Z = np.clip((X - self.xm) / self.xs, -CLIP, CLIP).astype(np.float64)
        self.t = (y - self.mu) / self.sd
        self.seed = seed

    def predict_all(self, Xe):
        Ze = np.clip((Xe - self.xm) / self.xs, -CLIP, CLIP)
        n, d = self.Z.shape
        ridges = np.array(ELM_AXES["ridge"])
        out = np.empty((int(np.prod(shape("elm"))), len(Xe)), np.float32)
        k = 0
        for hidden in ELM_AXES["hidden"]:
            rng = np.random.default_rng(1000 * self.seed + hidden)
            W = rng.standard_normal((d, hidden))
            b = rng.uniform(-1, 1, hidden)
            for scale in ELM_AXES["scale"]:
                H = np.tanh(self.Z @ W * scale / np.sqrt(d) * 2.0 + b)
                He = np.tanh(Ze @ W * scale / np.sqrt(d) * 2.0 + b)
                hm = H.mean(0)
                H -= hm
                He -= hm
                lam, V = np.linalg.eigh(H.T @ H / n)
                lam = np.clip(lam, 0, None)
                c = V.T @ (H.T @ (self.t - self.t.mean()) / n)
                beta = V @ (c[:, None] / (lam[:, None] + ridges[None, :]))
                pred = He @ beta + self.t.mean()
                out[k:k + len(ridges)] = (pred * self.sd + self.mu).T
                k += len(ridges)
        return out


FAMILIES = {"lgb": LGBFamily, "elm": ELMFamily}


def standard_features(task):
    s, tz = data.load_series(task)
    X, y, idx, _ = data.build_features(s, tz)
    return X, y, idx


def run_cell(job, load=standard_features, cache=CACHE, keep_val=False):
    """All splits of one (task, learner). Models with the same training cut are reused.

    keep_val also stores the P2 (validation-year) predictions of every configuration.
    """
    task, learner, years = job
    out_file = cache / f"{task}_{learner}.npz"
    if out_file.exists():
        return task, learner, 0.0
    t0 = time.time()
    X, y, idx = load(task)
    plans = {yr: data.splits(idx, yr) for yr in years}

    # group evaluation indices by identical training set so each model is fitted once
    groups: dict[bytes, list] = {}
    for yr, plan in plans.items():
        for proto, parts in plan.items():
            for tr, ev in parts:
                groups.setdefault(tr.tobytes(), [tr, []])[1].append((yr, proto, ev))

    sse, sae, cnt, preds = {}, {}, {}, {}
    for tr, uses in groups.values():
        need = np.unique(np.concatenate([ev for _, _, ev in uses]))
        fam = FAMILIES[learner](X[tr], y[tr])
        P = fam.predict_all(X[need])
        for yr, proto, ev in uses:
            cols = np.searchsorted(need, ev)
            err = P[:, cols].astype(np.float64) - y[ev]
            key = (yr, proto)
            sse[key] = sse.get(key, 0) + (err ** 2).sum(1)
            sae[key] = sae.get(key, 0) + np.abs(err).sum(1)
            cnt[key] = cnt.get(key, 0) + len(ev)
            if proto == "test":
                preds[yr] = P[:, cols]
            if proto == "P2" and keep_val:
                preds[f"val_{yr}"] = P[:, cols]

    save = {}
    for yr in years:
        level = np.mean(y[idx < data.ts(yr)])
        for proto in plans[yr]:
            save[f"rmse_{yr}_{proto}"] = np.sqrt(sse[(yr, proto)] / cnt[(yr, proto)]) / level
            save[f"mae_{yr}_{proto}"] = sae[(yr, proto)] / cnt[(yr, proto)] / level
        te = plans[yr]["test"][0][1]
        save[f"pred_{yr}"] = preds[yr]
        save[f"y_{yr}"] = y[te]
        save[f"time_{yr}"] = idx[te].tz_localize(None).values.astype("datetime64[h]").astype(np.int64)
        save[f"level_{yr}"] = level
        if keep_val:
            ev = plans[yr]["P2"][0][1]
            save[f"val_pred_{yr}"] = preds[f"val_{yr}"]
            save[f"val_y_{yr}"] = y[ev]
            save[f"val_time_{yr}"] = idx[ev].tz_localize(None).values.astype("datetime64[h]").astype(np.int64)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez(tmp, **save)
    tmp.rename(out_file)
    return task, learner, time.time() - t0


def build(tasks=data.TASKS, years=data.TEST_YEARS, learners=("elm", "lgb"), workers=4, log=print):
    jobs = [(t, l, tuple(years)) for l in learners for t in tasks]
    with Pool(workers) as pool:
        for task, learner, secs in pool.imap_unordered(run_cell, jobs):
            log(f"table {task} {learner} done in {secs:.0f}s")


if __name__ == "__main__":
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    build(log=lambda m: print(m, flush=True))
