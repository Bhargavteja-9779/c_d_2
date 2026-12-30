"""Manuscript tables, built from result files. One CSV per table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, TABLES = ROOT / "results", ROOT / "tables"
OPTS = ["TPE", "PSO", "GA", "DE", "GWO", "WOA"]


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table_data():
    rows = []
    for task in data.TASKS:
        s, tz = data.load_series(task)
        c, t = task.split("_")
        rows.append({"Country": c, "Series": t, "Hours": int(len(s)),
                     "Missing (%)": f"{100 * s.isna().mean():.2f}",
                     "Mean (GW)": f"{s.mean() / 1000:.2f}",
                     "Std. dev. (GW)": f"{s.std() / 1000:.2f}"})
    pd.DataFrame(rows).to_csv(TABLES / "table1_data.csv", index=False)


def table_accuracy():
    a = pd.read_csv(TABLES / "accuracy_by_target.csv").set_index(["model", "target"])
    names = [("persistence-24h", "Persistence (24 h)"), ("persistence-168h", "Persistence (168 h)"),
             ("ridge", "Ridge regression"), ("mlp", "MLP (64, 64), tuned, 5 seeds"),
             ("lightgbm-default", "LightGBM, default"), ("ELM-tuned-P2", "ELM, tuned (P2)"),
             ("ELM-tuned-P3", "ELM, tuned (P3)"), ("LightGBM-tuned-P2", "LightGBM, tuned (P2)"),
             ("LightGBM-tuned-P3", "LightGBM, tuned (P3)")]
    rows = []
    for key, label in names:
        row = {"Model": label}
        for t in data.TARGETS:
            v = a.loc[(key, t)]
            row[f"{t.title()} nRMSE / nMAE (%)"] = f"{100 * v.rmse:.2f} / {100 * v.mae:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "table2_accuracy.csv", index=False)


def table_protocols(st):
    names = {"P1": "P1 recent holdout", "P2": "P2 full-year holdout", "P3": "P3 rolling origin",
             "P4": "P4 shuffled days"}
    rows = []
    for l, key, lab in (("lgb", "primary_lgb", "LightGBM"), ("elm", "replication_elm", "ELM")):
        e = st["exhaustive"][l]
        for p, name in names.items():
            row = {"Learner": lab, "Protocol": name}
            if p == "P2":
                row |= {"Test nRMSE vs P2 (%) [95 % CI]": "reference", "Holm p": "-"}
            else:
                h = st[key]["protocols_vs_P2"][p]
                row |= {"Test nRMSE vs P2 (%) [95 % CI]": f"{h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]",
                        "Holm p": fmt_p(h["p_holm"])}
            row |= {"Spearman (val, test)": f"{e['spearman'][p]:.3f}",
                    "Selection gap (%)": f"{e['selection_gap_pct'][p]:.2f}"}
            rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "table3_protocols.csv", index=False)


def table_optimizers(st):
    rows = []
    for o in OPTS:
        row = {"Optimiser": o}
        for key, lab in (("primary_lgb", "LightGBM"), ("replication_elm", "ELM")):
            h, g = st[key]["H2"][o], st[key]["H3"]
            row[f"{lab}: test nRMSE vs RS (%) [95 % CI]"] = \
                f"{h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]"
            row[f"{lab}: Holm p"] = fmt_p(h["p_holm"])
            row[f"{lab}: gain val / test (%)"] = f"{g['gain_val_pct'][o]:.2f} / {g['gain_test_pct'][o]:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "table4_optimizers.csv", index=False)


def table_sensitivity(st):
    rows = []
    for key, label in (("primary_lgb", "LightGBM, 2018-2019, budget 50 (primary)"),
                       ("budget20_lgb", "LightGBM, budget 20"), ("budget100_lgb", "LightGBM, budget 100"),
                       ("year2018_lgb", "LightGBM, 2018 only"), ("year2019_lgb", "LightGBM, 2019 only"),
                       ("stress2020_lgb", "LightGBM, 2020 (stress)"),
                       ("replication_elm", "ELM, 2018-2019"), ("stress2020_elm", "ELM, 2020 (stress)")):
        h = st[key]["H1"]
        rows.append({"Setting": label,
                     "Protocol spread (%)": f"{h['mean_protocol_spread_pct']:.2f}",
                     "Temporal protocols only (%)": f"{h['temporal_only_mean_spread_pct']:.2f}",
                     "Optimiser spread (%)": f"{h['mean_optimizer_spread_pct']:.2f}",
                     "Series with protocol > optimiser": f"{h['test']['n_positive']}/{h['test']['n']}",
                     "p": fmt_p(h["test"]["p"])})
    pd.DataFrame(rows).to_csv(TABLES / "table5_sensitivity.csv", index=False)


def table_windows():
    w = json.loads((RESULTS / "windows.json").read_text())
    rows = []
    for key, label in (("lgb_2019", "LightGBM, test 2019"), ("elm_2019", "ELM, test 2019"),
                       ("lgb_2020", "LightGBM, test 2020"), ("elm_2020", "ELM, test 2020")):
        v = w[key]
        row = {"Setting": label}
        for m in ("2", "3", "6"):
            row[f"{m} months: mean / median (%)"] = (f"{v['mean_penalty_by_months'][m]:+.2f} / "
                                                     f"{v['median_penalty_by_months'][m]:+.2f}")
        row["p (2 vs 12 months)"] = fmt_p(v["two_month_vs_full"]["p"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "table6_windows.csv", index=False)


def main():
    TABLES.mkdir(exist_ok=True)
    st = json.loads((RESULTS / "statistics.json").read_text())
    table_data()
    table_accuracy()
    table_protocols(st)
    table_optimizers(st)
    table_sensitivity(st)
    table_windows()


if __name__ == "__main__":
    main()
