"""Rules that turn the 50 configurations of a random search into one forecast.

Every rule sees only validation-year predictions (protocol P2, split by calendar month) and
returns non-negative weights over the configurations; the weighted refitted models are then
scored on the test year. Residual cross-products are summed per month, so a resample of months
is just a weighted sum of twelve small matrices.
"""
from __future__ import annotations

import numpy as np

K = 10          # ensemble size of the plain top-k rule and steps of the greedy rule
BOOT = 100      # month-block bootstrap resamples


def monthly_grams(P: np.ndarray, y: np.ndarray, month: np.ndarray):
    """G[m] = sum over the hours of month m of e e^T, n[m] = hours. P is (configs, hours)."""
    E = P.astype(np.float64) - y
    ms = np.unique(month)
    G = np.stack([E[:, month == m] @ E[:, month == m].T for m in ms])
    n = np.array([(month == m).sum() for m in ms], float)
    return G, n


def one(c: int, size: int) -> np.ndarray:
    w = np.zeros(size)
    w[c] = 1.0
    return w


def top_k(mse: np.ndarray, k: int) -> np.ndarray:
    w = np.zeros(len(mse))
    w[np.argsort(mse)[:k]] = 1.0 / k
    return w


def greedy(M: np.ndarray, steps: int = K) -> np.ndarray:
    """Forward ensemble selection with replacement (Caruana et al. 2004) on the MSE matrix M."""
    size = len(M)
    counts = np.zeros(size)
    cross = np.zeros(size)          # sum of M rows of the members chosen so far
    total = 0.0                     # c^T M c
    for k in range(1, steps + 1):
        cand = (total + 2 * cross + np.diag(M)) / k ** 2
        j = int(np.argmin(cand))
        total += 2 * cross[j] + M[j, j]
        cross += M[j]
        counts[j] += 1
    return counts / counts.sum()


def rules(G: np.ndarray, n: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    size = G.shape[1]
    M = G.sum(0) / n.sum()
    mse = np.diag(M).copy()
    # monthly RMSE of each configuration relative to the best configuration of that month
    r = np.sqrt(np.stack([np.diag(g) / k for g, k in zip(G, n)]))
    r = r / r.min(1, keepdims=True)

    out = {"best": one(int(np.argmin(mse)), size),
           "top3": top_k(mse, 3), "top5": top_k(mse, 5), "top10": top_k(mse, K),
           "greedy": greedy(M),
           "month-balanced": one(int(np.argmin(r.mean(0))), size),
           "month-stable": one(int(np.argmin(r.mean(0) + r.std(0))), size)}
    inv = np.zeros(size)
    best10 = np.argsort(mse)[:K]
    inv[best10] = 1.0 / mse[best10]
    out["top10-inverse"] = inv / inv.sum()

    rng = np.random.default_rng(seed)
    bag_best, bag_greedy, bag_top = np.zeros(size), np.zeros(size), np.zeros(size)
    months = len(n)
    for _ in range(BOOT):
        take = np.bincount(rng.integers(0, months, months), minlength=months)
        Mb = np.tensordot(take, G, 1) / float(take @ n)
        d = np.diag(Mb)
        bag_best[int(np.argmin(d))] += 1
        bag_greedy += greedy(Mb)
        bag_top += top_k(d, K)
    out["bag-best"] = bag_best / BOOT
    out["bag-greedy"] = bag_greedy / BOOT
    out["bag-top10"] = bag_top / BOOT
    return out


def evaluate(Pv, yv, month, Pt, yt, level, draws) -> dict[str, float]:
    """Mean test nRMSE of each rule over the random-search draws (rows of config indices)."""
    total: dict[str, float] = {}
    for seed, ids in enumerate(draws):
        G, n = monthly_grams(Pv[ids], yv, month)
        A = Pt[ids].astype(np.float64)
        for name, w in rules(G, n, seed).items():
            used = np.flatnonzero(w)
            err = w[used] @ A[used] - yt
            total[name] = total.get(name, 0.0) + float(np.sqrt(np.mean(err ** 2)) / level)
    return {k: v / len(draws) for k, v in total.items()}


def month_of(hours: np.ndarray) -> np.ndarray:
    """Calendar month (0-11) from integer hours since 1970."""
    return hours.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12
