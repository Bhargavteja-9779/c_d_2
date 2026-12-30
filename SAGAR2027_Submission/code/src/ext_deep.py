"""Deep residual network for day-ahead forecasting: past 168 hours + calendar -> the next 24 hours.

The error tables have the same layout as those of the other learners.
"""
from __future__ import annotations

import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402

CACHE = data.ROOT / "cache" / "deep"
AXES = {"learning_rate": [3e-4, 1e-3, 3e-3, 1e-2], "width": [64, 256], "blocks": [1, 3],
        "dropout": [0.0, 0.2], "epochs": [5, 10, 20, 40, 80]}
grid.AXES["deep"] = AXES
BATCH = 64
YEARS = (2018, 2019)


class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(width, width))

    def forward(self, x):
        return torch.relu(x + self.f(x))


def network(inputs, width, blocks, dropout):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                         *[Block(width, dropout) for _ in range(blocks)], nn.Linear(width, 24))


def daily_samples(task):
    """One row per UTC day D. Inputs use hours before D only."""
    s, tz = data.load_series(task)
    filled = s.copy()
    for k in (1, 2, 7):
        filled = filled.fillna(filled.shift(24 * k))
    full = s.index.floor("D").unique()
    n = len(s) // 24
    assert len(s) == 24 * n and s.index[0].hour == 0
    past = filled.to_numpy().reshape(n, 24)
    target = s.to_numpy().reshape(n, 24)
    X = np.stack([past[d - 7:d].ravel() for d in range(7, n)])
    days = full[7:]
    local = days.tz_localize(None)
    doy, dow = local.dayofyear.to_numpy(), local.dayofweek.to_numpy()
    cal = np.column_stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                           np.eye(7)[dow]])
    Y = target[7:]
    ok = ~np.isnan(X).any(1) & (np.isfinite(Y).sum(1) > 0) & (days >= s.index[0] + pd.Timedelta(days=15))
    return X[ok], cal[ok].astype(np.float32), Y[ok], days[ok]


def train_predict(Xtr, Ytr, Xev, lr, width, blocks, dropout, seed=0):
    """Train once and read predictions at each epoch checkpoint."""
    torch.manual_seed(seed)
    net = network(Xtr.shape[1], width, blocks, dropout)
    optim = torch.optim.Adam(net.parameters(), lr=lr)
    mask = torch.isfinite(Ytr)
    target = torch.nan_to_num(Ytr)
    gen = torch.Generator().manual_seed(seed)
    out, epoch = [], 0
    for stop in AXES["epochs"]:
        net.train()
        while epoch < stop:
            for batch in torch.randperm(len(Xtr), generator=gen).split(BATCH):
                err = (net(Xtr[batch]) - target[batch]) * mask[batch]
                loss = (err ** 2).sum() / mask[batch].sum()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            epoch += 1
        net.eval()
        with torch.no_grad():
            out.append(net(Xev).numpy().copy())
    return np.stack(out)


def run_cell(task):
    out_file = CACHE / f"{task}_deep.npz"
    if out_file.exists():
        return task, 0.0
    torch.set_num_threads(1)
    t0 = time.time()
    X, cal, Y, days = daily_samples(task)
    hours = (days.tz_localize(None).values.astype("datetime64[h]").astype(np.int64)[:, None]
             + np.arange(24)[None, :])
    index = days.repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(days)), unit="h")
    y_hour = Y.ravel()
    seen = np.isfinite(y_hour)

    # the split rules are applied to hours, then mapped to whole days
    plans = {}
    for yr in YEARS:
        plans[yr] = {proto: [(np.unique(tr // 24), np.unique(ev // 24)) for tr, ev in parts]
                     for proto, parts in data.splits(index, yr).items()}
    groups: dict[bytes, list] = {}
    for yr, plan in plans.items():
        for proto, parts in plan.items():
            for tr, ev in parts:
                groups.setdefault(tr.tobytes(), [tr, []])[1].append((yr, proto, ev))

    n_cfg = int(np.prod([len(v) for v in AXES.values()]))
    sse, sae, cnt, keep = {}, {}, {}, {}
    for tr, uses in groups.values():
        need = np.unique(np.concatenate([ev for _, _, ev in uses]))
        hist = X[tr]
        mu, sd = hist.mean(), hist.std()
        z = lambda a: np.clip((a - mu) / sd, -grid.CLIP, grid.CLIP).astype(np.float32)
        Xtr = torch.from_numpy(np.hstack([z(X[tr]), cal[tr]]))
        Ytr = torch.from_numpy(((Y[tr] - mu) / sd).astype(np.float32))
        Xev = torch.from_numpy(np.hstack([z(X[need]), cal[need]]))
        P = np.empty((n_cfg, len(need), 24), np.float32)
        k = 0
        for lr, width, blocks, dropout in itertools.product(*list(AXES.values())[:-1]):
            P[k:k + len(AXES["epochs"])] = train_predict(Xtr, Ytr, Xev, lr, width, blocks, dropout) * sd + mu
            k += len(AXES["epochs"])
        for yr, proto, ev in uses:
            rows = np.searchsorted(need, ev)
            pred = P[:, rows].reshape(n_cfg, -1)
            obs = Y[ev].ravel()
            ok = np.isfinite(obs)
            pred, obs = pred[:, ok], obs[ok]
            err = pred.astype(np.float64) - obs
            key = (yr, proto)
            sse[key] = sse.get(key, 0) + (err ** 2).sum(1)
            sae[key] = sae.get(key, 0) + np.abs(err).sum(1)
            cnt[key] = cnt.get(key, 0) + len(obs)
            if proto in ("P2", "test"):
                keep[key] = (pred, obs, hours[ev].ravel()[ok])

    save = {}
    for yr in YEARS:
        level = y_hour[seen & (index < data.ts(yr))].mean()
        for proto in plans[yr]:
            save[f"rmse_{yr}_{proto}"] = np.sqrt(sse[(yr, proto)] / cnt[(yr, proto)]) / level
            save[f"mae_{yr}_{proto}"] = sae[(yr, proto)] / cnt[(yr, proto)] / level
        for proto, tag in (("test", ""), ("P2", "val_")):
            pred, obs, when = keep[(yr, proto)]
            save[f"{tag}pred_{yr}"], save[f"{tag}y_{yr}"], save[f"{tag}time_{yr}"] = pred, obs, when
        save[f"level_{yr}"] = level
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez(tmp, **save)
    tmp.rename(out_file)
    return task, time.time() - t0


if __name__ == "__main__":
    with Pool(4) as pool:
        for task, secs in pool.imap_unordered(run_cell, data.TASKS):
            print(f"table {task} deep done in {secs:.0f}s", flush=True)
