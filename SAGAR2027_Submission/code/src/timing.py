"""Wall-clock cost on one thread: model fits and search overhead. Run on an idle machine."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import grid  # noqa: E402
import optimizers as opt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def main():
    s, tz = data.load_series("DE_load")
    X, y, idx, _ = data.build_features(s, tz)
    train, test = idx < data.ts(2019), (idx >= data.ts(2019)) & (idx < data.ts(2020))
    out = {"series": "DE_load", "train_rows": int(train.sum())}
    for learner, fam in grid.FAMILIES.items():
        t0 = time.perf_counter()
        fam(X[train], y[train]).predict_all(X[test])
        secs = time.perf_counter() - t0
        out[learner] = {"full_grid_seconds": secs, "configs": int(np.prod(grid.shape(learner))),
                        "seconds_per_config": secs / int(np.prod(grid.shape(learner)))}
    table = np.load(grid.CACHE / "DE_load_lgb.npz")["rmse_2019_P2"].reshape(grid.shape("lgb"))
    out["search_overhead_seconds_budget50"] = {}
    for name in opt.OPTIMIZERS:
        opt.run(name, table, 50, 999)                      # warm-up (imports)
        t0 = time.perf_counter()
        for seed in range(10):
            opt.run(name, table, 50, seed)
        out["search_overhead_seconds_budget50"][name] = (time.perf_counter() - t0) / 10
    (RESULTS / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
