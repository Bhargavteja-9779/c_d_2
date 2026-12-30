# Search algorithm or validation protocol? Code for the SAGAR2027 study

## Requirements
Python 3.13 (tested), 4 CPU cores, about 8 GB RAM and 3 GB of free disk. No GPU.
`pandoc` is needed only to rebuild the manuscript.

```bash
pip install -r requirements.txt
```

## Data
Open Power System Data, `time_series` 60-minute file, release 2020-10-06.
`run_all.py` downloads it to `data/` at the repository root and checks its SHA-256 prefix.
Please cite the data source; its licence terms are on the OPSD site.

## Reproduce

```bash
python run_all.py --mode quick
```

Smoke test on two series with the ELM and 5 seeds. Output goes to `quick_results/`
and `cache_quick/`; it does **not** reproduce the paper's numbers.

```bash
python run_all.py --mode full
```

All error tables, replays, reference models, statistics, figures and tables.
About 3 hours on 4 cores, most of it LightGBM fits.

```bash
python src/manuscript.py
```

Rebuilds `manuscript/SAGAR2027_Manuscript.docx` from the result files.

```bash
python src/manuscript_short.py
```

Builds the 7-page version, `manuscript/SAGAR2027_Manuscript_short.docx`, from the same results.

```bash
python src/manuscript_6p.py
```

Builds the 6-page version in the conference template. Put the template from the organisers at
`data/template.docx` (it is not redistributed here); LibreOffice is needed for the page count.
Author details are read from `data/authors.json` if present (not committed); `--anonymous` ignores it.

```bash
pytest -q
```

Checks that inputs never use the forecast day or later, that splits are ordered in
time, that the fast ELM solver matches a direct ridge solution, and that every search
algorithm uses exactly its budget reproducibly.

## Layout
| Path | Content |
|---|---|
| `src/data.py` | download, causal features, splits |
| `src/grid.py` | LightGBM and ELM grids; one error table per series and learner |
| `src/optimizers.py` | RS, TPE, PSO, GA, DE, GWO, WOA on a discrete grid |
| `src/replay.py` | replays the searches; writes `results/raw_results.csv.gz` |
| `src/baselines.py` | persistence, ridge, MLP, default LightGBM |
| `src/analysis.py` | statistics; `results/statistics.json`, `metrics.json` |
| `src/figures.py`, `src/tables.py` | figures and tables from result files |
| `config/study.yaml` | record of the fixed settings (values live in `src/`) |
| `../supplementary/PROTOCOL.md` | hypotheses written before training |

Finished error tables and replays are cached in `cache/`. **Delete `cache/` after
changing any code in `data.py`, `grid.py`, `optimizers.py` or `replay.py`.**

## Seeds
Searches use `numpy.random.default_rng([seed, budget, algorithm_index])`, seeds 0-49.
LightGBM uses seed 0 with `deterministic=True`. ELM weights use seed = hidden size.
