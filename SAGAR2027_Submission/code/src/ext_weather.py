"""Hourly reanalysis-based weather from NASA POWER, averaged over fixed points per country.

Reanalysis is the weather that actually happened, not a forecast. Results that use it are an upper
bound on what day-ahead weather forecasts could add.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

DIR = data.ROOT / "data" / "weather"
VARS = ["T2M", "ALLSKY_SFC_SW_DWN", "WS50M", "CLOUD_AMT"]
# fixed before any model was run: five spread-out points per country (latitude, longitude)
POINTS = {
    "DE": [(53.6, 10.0), (52.5, 13.4), (50.9, 7.0), (50.1, 8.7), (48.1, 11.6)],
    "FR": [(48.9, 2.35), (45.8, 4.8), (43.3, 5.4), (47.2, -1.55), (50.6, 3.1)],
    "GB": [(51.5, -0.1), (52.5, -1.9), (53.5, -2.2), (55.9, -3.2), (54.9, -1.6)],
    "ES": [(40.4, -3.7), (41.4, 2.2), (37.4, -6.0), (41.65, -0.9), (42.8, -5.6)],
}


def fetch(country: str, i: int, lat: float, lon: float) -> pd.DataFrame:
    path = DIR / f"{country}_{i}.json"
    if not path.exists():
        url = ("https://power.larc.nasa.gov/api/temporal/hourly/point?"
               f"parameters={','.join(VARS)}&community=RE&latitude={lat}&longitude={lon}"
               "&start=20150101&end=20200930&format=JSON&time-standard=UTC")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=300) as r:
                    body = r.read()
                break
            except urllib.error.HTTPError as e:
                if attempt == 3:
                    raise RuntimeError(f"{e.code}: {e.read().decode()[:300]}") from e
                time.sleep(30)
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        time.sleep(2)
    params = json.loads(path.read_text())["properties"]["parameter"]
    out = pd.DataFrame({v: pd.Series(params[v]) for v in VARS})
    out.index = pd.to_datetime(out.index, format="%Y%m%d%H", utc=True)
    return out


def country_weather(country: str) -> pd.DataFrame:
    frames = [fetch(country, i, *p) for i, p in enumerate(POINTS[country])]
    # -999 marks a missing value; average the points that have data, then carry earlier hours forward
    stack = pd.concat(frames).replace(-999.0, np.nan)
    out = stack.groupby(level=0).mean()
    gaps = out.isna().mean()
    print(f"{country} share of hours with no value: {gaps.round(4).to_dict()}", flush=True)
    assert gaps.max() < 0.02, f"too many missing weather values for {country}"
    out = out.ffill().bfill()
    return out.astype(np.float32)


if __name__ == "__main__":
    for c in POINTS:
        w = country_weather(c)
        print(c, len(w), w.mean().round(1).to_dict(), flush=True)
