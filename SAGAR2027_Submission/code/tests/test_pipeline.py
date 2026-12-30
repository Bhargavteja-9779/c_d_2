"""Leakage, split and optimiser checks. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import grid  # noqa: E402
import optimizers as opt  # noqa: E402


def synthetic():
    idx = pd.date_range("2015-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.Series(100 + rng.normal(size=len(idx)).cumsum() * 0.1, index=idx)


def test_features_ignore_same_day_and_future():
    """Changing every value from day D onwards must not change any feature of day D."""
    s = synthetic()
    day = pd.Timestamp("2017-06-15", tz="UTC")
    X0, _, idx, _ = data.build_features(s, "Europe/Berlin")
    changed = s.copy()
    changed[changed.index >= day] += 1000.0
    X1, _, idx1, _ = data.build_features(changed, "Europe/Berlin")
    sel = (idx >= day) & (idx < day + pd.Timedelta(days=1))
    assert sel.sum() == 24 and idx.equals(idx1)
    np.testing.assert_array_equal(X0[sel], X1[sel])


@pytest.mark.parametrize("year", [2018, 2019])
def test_temporal_splits_train_strictly_before_evaluation(year):
    idx = synthetic().index
    plan = data.splits(idx, year)
    for proto in ("P1", "P2", "P3", "test"):
        for train, ev in plan[proto]:
            assert idx[train].max() < idx[ev].min()
    for proto in ("P1", "P2", "P3", "P4"):
        for train, ev in plan[proto]:
            assert idx[ev].max() < data.ts(year)           # test year never used to select
            assert len(np.intersect1d(train, ev)) == 0
    tr, ev = plan["P4"][0]                                 # shuffled, hence temporally mixed
    assert idx[tr].max() > idx[ev].min()


def test_elm_matches_direct_ridge_solution():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    y = X @ np.arange(5) + rng.normal(size=300)
    P = grid.ELMFamily(X, y).predict_all(X)
    hidden, scale, lam = 50, grid.ELM_AXES["scale"][5], grid.ELM_AXES["ridge"][4]
    r = np.random.default_rng(hidden)
    W, b = r.standard_normal((5, hidden)), r.uniform(-1, 1, hidden)
    Z = np.clip((X - X.mean(0)) / (X.std(0) + 1e-9), -grid.CLIP, grid.CLIP).astype(np.float64)
    H = np.tanh(Z @ W * scale / np.sqrt(5) * 2.0 + b)
    Hc = H - H.mean(0)
    t = (y - y.mean()) / y.std()
    beta = np.linalg.solve(Hc.T @ Hc / 300 + lam * np.eye(hidden), Hc.T @ (t - t.mean()) / 300)
    direct = (Hc @ beta + t.mean()) * y.std() + y.mean()
    k = np.ravel_multi_index((0, 5, 4), grid.shape("elm"))
    np.testing.assert_allclose(P[k], direct, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", list(opt.OPTIMIZERS))
def test_optimizers_use_exact_budget_and_are_reproducible(name):
    if name == "TPE":
        pytest.importorskip("optuna")
    v = np.random.default_rng(1).random((4, 4, 4, 2, 5))
    a, b = opt.run(name, v, 30, 3), opt.run(name, v, 30, 3)
    assert a == b and len(a) == len(set(a)) == 30


def test_elm_stays_bounded_when_a_near_constant_input_jumps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    X[:, 3] = 0.0
    X[:2, 3] = 1.0                                   # almost constant in training
    y = X[:, 0] + 0.1 * rng.normal(size=2000)
    test = X[:50].copy()
    test[:, 3] = 100.0
    fam = grid.ELMFamily(X, y)
    assert np.abs(fam.Z).max() <= grid.CLIP
    assert np.isfinite(fam.predict_all(test)).all()
