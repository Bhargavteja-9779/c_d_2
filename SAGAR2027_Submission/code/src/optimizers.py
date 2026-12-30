"""Seven search algorithms on a finite grid, replayed against a table of validation errors.

Every optimiser receives the same budget of *distinct* configurations; asking again for
an already-evaluated configuration costs nothing. Continuous optimisers work in [0,1]^d
and positions are rounded to the nearest grid level.
"""
from __future__ import annotations

import numpy as np


class BudgetSpent(Exception):
    pass


class Stagnated(Exception):
    """A population has collapsed onto configurations it has already evaluated."""


STALL_LIMIT = 100  # consecutive re-visits before a population method is restarted


class Table:
    def __init__(self, values: np.ndarray, budget: int, restart: bool = True):
        self.v = values                      # d-dimensional validation-error array
        self.hi = np.array(values.shape) - 1
        self.budget = budget
        self.seen: dict[tuple, float] = {}
        self.calls = 0
        self.stall = 0
        self.restart = restart

    def ask(self, idx: tuple) -> float:
        self.calls += 1
        if idx not in self.seen:
            if len(self.seen) >= self.budget:
                raise BudgetSpent
            self.seen[idx] = float(self.v[idx])
            self.stall = 0
            if len(self.seen) >= self.budget:
                raise BudgetSpent
        else:
            self.stall += 1
            if self.restart and self.stall >= STALL_LIMIT:
                self.stall = 0
                raise Stagnated
        if self.calls > 100 * self.budget:
            raise BudgetSpent
        return self.seen[idx]

    def at(self, x: np.ndarray) -> float:
        return self.ask(tuple(np.rint(np.clip(x, 0, 1) * self.hi).astype(int).tolist()))

    def best(self) -> tuple:
        return min(self.seen, key=self.seen.get)


def random_search(t: Table, rng: np.random.Generator):
    flat = rng.choice(t.v.size, size=min(t.budget, t.v.size), replace=False)
    for i in flat:
        t.ask(tuple(int(j) for j in np.unravel_index(i, t.v.shape)))


def pso(t, rng, n=10, w=0.729, c1=1.494, c2=1.494):
    d = t.v.ndim
    x, vel = rng.random((n, d)), rng.uniform(-0.5, 0.5, (n, d))
    pb, pf = x.copy(), np.array([t.at(p) for p in x])
    while True:
        g = pb[pf.argmin()]
        vel = w * vel + c1 * rng.random((n, d)) * (pb - x) + c2 * rng.random((n, d)) * (g - x)
        vel = np.clip(vel, -0.5, 0.5)
        x = np.clip(x + vel, 0, 1)
        for i in range(n):
            f = t.at(x[i])
            if f < pf[i]:
                pb[i], pf[i] = x[i].copy(), f


def ga(t, rng, n=10, pc=0.9, elite=1):
    d = t.v.ndim
    x = rng.random((n, d))
    f = np.array([t.at(p) for p in x])
    while True:
        def pick():
            a, b = rng.integers(n, size=2)
            return x[a] if f[a] <= f[b] else x[b]
        children = [x[i].copy() for i in np.argsort(f)[:elite]]
        while len(children) < n:
            p, q = pick(), pick()
            child = np.where(rng.random(d) < 0.5, p, q) if rng.random() < pc else p.copy()
            mutate = rng.random(d) < 1.0 / d
            child = np.where(mutate, rng.random(d), child)
            children.append(child)
        x = np.array(children)
        f = np.array([t.at(p) for p in x])


def de(t, rng, n=10, F=0.5, CR=0.9):
    d = t.v.ndim
    x = rng.random((n, d))
    f = np.array([t.at(p) for p in x])
    while True:
        for i in range(n):
            a, b, c = rng.choice([j for j in range(n) if j != i], 3, replace=False)
            mutant = np.clip(x[a] + F * (x[b] - x[c]), 0, 1)
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            trial = np.where(cross, mutant, x[i])
            ft = t.at(trial)
            if ft <= f[i]:
                x[i], f[i] = trial, ft


def gwo(t, rng, n=10):
    d = t.v.ndim
    x = rng.random((n, d))
    f = np.array([t.at(p) for p in x])
    iters = max(1, (t.budget - len(t.seen)) // n)
    leaders = [(f[i], x[i].copy()) for i in np.argsort(f)[:3]]
    it = 0
    while True:
        a = max(0.0, 2.0 - 2.0 * it / iters)
        new = np.zeros_like(x)
        for _, lead in leaders:
            A = a * (2 * rng.random((n, d)) - 1)
            C = 2 * rng.random((n, d))
            new += lead - A * np.abs(C * lead - x)
        x = np.clip(new / 3.0, 0, 1)
        for i in range(n):
            f[i] = t.at(x[i])
            leaders = sorted(leaders + [(f[i], x[i].copy())], key=lambda z: z[0])[:3]
        it += 1


def woa(t, rng, n=10, b=1.0):
    d = t.v.ndim
    x = rng.random((n, d))
    f = np.array([t.at(p) for p in x])
    best_f, best = f.min(), x[f.argmin()].copy()
    iters = max(1, (t.budget - len(t.seen)) // n)
    it = 0
    while True:
        a = max(0.0, 2.0 - 2.0 * it / iters)
        for i in range(n):
            A = a * (2 * rng.random(d) - 1)
            C = 2 * rng.random(d)
            if rng.random() < 0.5:
                ref = best if np.abs(A).max() < 1 else x[rng.integers(n)]
                x[i] = ref - A * np.abs(C * ref - x[i])
            else:
                l = rng.uniform(-1, 1)
                x[i] = np.abs(best - x[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
            x[i] = np.clip(x[i], 0, 1)
            fi = t.at(x[i])
            if fi < best_f:
                best_f, best = fi, x[i].copy()
        it += 1


def tpe(t, rng):
    """Optuna's TPE with ordinal integer parameters."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=int(rng.integers(2**31))))
    hi = t.hi.tolist()
    while True:
        trial = study.ask()
        idx = tuple(trial.suggest_int(f"p{k}", 0, h) for k, h in enumerate(hi))
        study.tell(trial, t.ask(idx))


OPTIMIZERS = {"RS": random_search, "TPE": tpe, "PSO": pso, "GA": ga, "DE": de,
              "GWO": gwo, "WOA": woa}


def run(name: str, values: np.ndarray, budget: int, seed: int) -> list[tuple]:
    """Return the distinct grid indices in the order they were first evaluated.

    Population methods restart (keeping the evaluation memory) when they stall, so
    every method spends the whole budget. TPE keeps its history and is not restarted.
    """
    budget = min(budget, values.size)
    t = Table(values, budget, restart=name not in ("RS", "TPE"))
    rng = np.random.default_rng([seed, budget, sorted(OPTIMIZERS).index(name)])
    while len(t.seen) < budget:
        try:
            OPTIMIZERS[name](t, rng)
            break
        except Stagnated:
            continue
        except BudgetSpent:
            break
    return list(t.seen)
