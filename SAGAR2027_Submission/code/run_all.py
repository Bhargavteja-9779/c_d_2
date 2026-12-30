#!/usr/bin/env python3
"""Reproduce the study:  python run_all.py --mode quick | full"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent / "src"))


def hardware() -> dict:
    info = dict(cpus=os.cpu_count(), machine=platform.machine(), python=platform.python_version(),
                cuda=shutil.which("nvidia-smi") is not None,
                apple_mps=platform.system() == "Darwin" and platform.machine() == "arm64")
    info["note"] = "both learners run on CPU; no accelerator is used"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    import analysis, baselines, checks, data, figures, grid, replay, tables, timing, windows

    hw = hardware()
    print(json.dumps(hw), flush=True)
    data.download()
    stamp = {}

    def stage(name, fn):
        t0 = time.time()
        fn()
        stamp[name] = round(time.time() - t0, 1)
        print(f"== {name}: {stamp[name]} s", flush=True)

    if args.mode == "quick":
        # Small smoke test in a separate folder: shows that the pipeline runs, not the results.
        grid.CACHE = data.ROOT / "cache_quick"
        out = data.ROOT / "quick_results"
        replay.RESULTS = baselines.RESULTS = out
        tasks, years = ["DE_load", "ES_solar"], (2019,)
        out.mkdir(exist_ok=True)
        stage("error_tables", lambda: grid.build(tasks, years, ("elm",), args.workers))
        stage("replay", lambda: replay.main(tasks, years, ("elm",), seeds=5, workers=args.workers))
        stage("baselines", lambda: baselines.main(tasks, years, args.workers))
        print(f"quick mode finished; output in {out}")
        return

    stage("error_tables", lambda: grid.build(workers=args.workers))
    stage("replay", lambda: replay.main(workers=args.workers))
    stage("baselines", lambda: baselines.main(workers=args.workers))
    stage("statistics", analysis.main)
    stage("window_ablation", windows.main)
    stage("timing", timing.main)
    stage("robustness_checks", checks.main)
    stage("figures", figures.main)
    stage("tables", tables.main)
    (analysis.RESULTS / "logs" / "run_info.json").write_text(json.dumps(dict(hardware=hw, seconds=stamp), indent=1))


if __name__ == "__main__":
    main()
