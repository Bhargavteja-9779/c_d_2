"""Data loading, causal feature construction and split definitions."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_URL = ("https://data.open-power-system-data.org/time_series/2020-10-06/"
            "time_series_60min_singleindex.csv")
DATA_SHA256_PREFIX = "6a7f2bc571314cbf9c321cc0343"
DATA_FILE = ROOT / "data" / "time_series_60min_singleindex.csv"

COUNTRIES = {"DE": ("DE", "Europe/Berlin"), "FR": ("FR", "Europe/Paris"),
             "GB": ("GB_GBN", "Europe/London"), "ES": ("ES", "Europe/Madrid")}
TARGETS = {"load": "load_actual_entsoe_transparency",
           "solar": "solar_generation_actual",
           "wind": "wind_onshore_generation_actual"}
TASKS = [f"{c}_{t}" for c in COUNTRIES for t in TARGETS]
TEST_YEARS = (2018, 2019, 2020)
PRIMARY_YEARS = (2018, 2019)
START, END = "2015-01-01", "2020-09-30 23:00"


def download() -> Path:
    """Fetch the OPSD file once and check its digest."""
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    if not digest.startswith(DATA_SHA256_PREFIX):
        raise RuntimeError(f"unexpected data digest {digest}")
    return DATA_FILE


def load_series(task: str) -> tuple[pd.Series, str]:
    country, target = task.split("_")
    prefix, tz = COUNTRIES[country]
    col = f"{prefix}_{TARGETS[target]}"
    df = pd.read_csv(DATA_FILE, usecols=["utc_timestamp", col])
    s = pd.Series(df[col].to_numpy(float),
                  index=pd.to_datetime(df["utc_timestamp"], utc=True))
    s = s.loc[START:END]
    return s.asfreq("h"), tz


def build_features(s: pd.Series, tz: str) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, list[str]]:
    """Features for hour t use only values from days before the day of t (UTC days)."""
    # Gaps in the *inputs* are filled with the same hour of an earlier day (causal).
    filled = s.copy()
    for k in (1, 2, 7):
        filled = filled.fillna(filled.shift(24 * k))
    f = {f"lag{h}": filled.shift(h) for h in (24, 48, 72, 168, 336)}
    daily = filled.resample("D").agg(["mean", "min", "max"])
    day = s.index.floor("D")
    for stat in ("mean", "min", "max"):
        f[f"prevday_{stat}"] = pd.Series(daily[stat].shift(1).reindex(day).to_numpy(), index=s.index)
    f["prevweek_mean"] = pd.Series(
        daily["mean"].shift(1).rolling(7).mean().reindex(day).to_numpy(), index=s.index)
    f["samehour_week_mean"] = sum(filled.shift(24 * d) for d in range(1, 8)) / 7.0
    local = s.index.tz_convert(tz)
    hour, doy = local.hour.to_numpy(), local.dayofyear.to_numpy()
    f["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24), index=s.index)
    f["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24), index=s.index)
    f["doy_sin"] = pd.Series(np.sin(2 * np.pi * doy / 365.25), index=s.index)
    f["doy_cos"] = pd.Series(np.cos(2 * np.pi * doy / 365.25), index=s.index)
    f["dow"] = pd.Series(local.dayofweek.to_numpy(float), index=s.index)
    f["weekend"] = pd.Series((local.dayofweek >= 5).astype(float), index=s.index)
    X = pd.DataFrame(f)
    keep = s.notna() & (s.index >= s.index[0] + pd.Timedelta(days=15))
    keep &= X.notna().all(axis=1)
    return (X[keep].to_numpy(np.float32), s[keep].to_numpy(np.float64),
            s.index[keep], list(X.columns))


def ts(y: int, m: int = 1) -> pd.Timestamp:
    return pd.Timestamp(year=y, month=m, day=1, tz="UTC")


def splits(index: pd.DatetimeIndex, year: int, seed: int = 0) -> dict:
    """Index arrays (train, evaluate) for one test year."""
    v = year - 1
    pos = np.arange(len(index))

    def between(a, b):
        return pos[(index >= a) & (index < b)]

    def before(a):
        return pos[index < a]

    out = {
        "P1": [(before(ts(v, 11)), between(ts(v, 11), ts(year)))],
        "P2": [(before(ts(v)), between(ts(v), ts(year)))],
        "P3": [(before(ts(v, m)), between(ts(v, m), ts(v, m + 3) if m < 10 else ts(year)))
               for m in (1, 4, 7, 10)],
        "test": [(before(ts(year)), between(ts(year), ts(year + 1)))],
    }
    pre = before(ts(year))
    days = index[pre].floor("D")
    uniq = days.unique()
    rng = np.random.default_rng(seed + year)
    chosen = uniq[rng.choice(len(uniq), size=int(round(0.2 * len(uniq))), replace=False)]
    held = days.isin(chosen)
    out["P4"] = [(pre[~held], pre[held])]
    return out
