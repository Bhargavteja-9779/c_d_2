"""Error tables for the extensions: new countries, and weather inputs on the original series.

    python src/ext_run.py new BE CZ AT RO
    python src/ext_run.py weather
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
import ext_weather  # noqa: E402
import grid  # noqa: E402

# chosen by rule, see PROTOCOL_EXTENSION.md
NEW_COUNTRIES = {"BE": ("BE", "Europe/Brussels"), "CZ": ("CZ", "Europe/Prague"),
                 "AT": ("AT", "Europe/Vienna"), "RO": ("RO", "Europe/Bucharest"),
                 "GR": ("GR", "Europe/Athens"), "PT": ("PT", "Europe/Lisbon"),
                 "BG": ("BG", "Europe/Sofia"), "DK": ("DK", "Europe/Copenhagen")}
ORIGINAL = list(data.TASKS)
NEW_TASKS = [f"{c}_{t}" for c in NEW_COUNTRIES for t in data.TARGETS]
data.COUNTRIES.update(NEW_COUNTRIES)
YEARS = (2018, 2019)
NEW_CACHE = data.ROOT / "cache" / "new"
WEATHER_CACHE = data.ROOT / "cache" / "weather"


def load_new(task):
    """Same features; fall back to total wind where onshore wind is not reported."""
    country, target = task.split("_")
    if target == "wind":
        header = pd.read_csv(data.DATA_FILE, nrows=0).columns
        if f"{data.COUNTRIES[country][0]}_{data.TARGETS['wind']}" not in header:
            data.TARGETS["wind"] = "wind_generation_actual"
            try:
                return grid.standard_features(task)
            finally:
                data.TARGETS["wind"] = "wind_onshore_generation_actual"
    return grid.standard_features(task)


def load_weather(task):
    """The 16 standard inputs plus the weather of the target hour."""
    X, y, idx = grid.standard_features(task)
    w = ext_weather.country_weather(task.split("_")[0]).reindex(idx)
    assert not w.isna().any().any()
    return np.hstack([X, w.to_numpy(np.float32)]), y, idx


def run_new(job):
    return grid.run_cell(job, load=load_new, cache=NEW_CACHE, keep_val=True)


def run_weather(job):
    return grid.run_cell(job, load=load_weather, cache=WEATHER_CACHE, keep_val=True)


def main(kind, countries):
    tasks = ([t for t in NEW_TASKS if not countries or t.split("_")[0] in countries]
             if kind == "new" else ORIGINAL)
    fn = {"new": run_new, "weather": run_weather}[kind]
    with Pool(4) as pool:
        for learner in ("elm", "lgb"):
            jobs = [(t, learner, YEARS) for t in tasks]
            for task, ln, secs in pool.imap_unordered(fn, jobs):
                print(f"table {task} {ln} done in {secs:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
