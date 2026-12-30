# Round 1: claims against evidence

> Self-review by the same AI assistant that did the work. It is not independent peer review.

| Severity | Finding | Action |
|---|---|---|
| Major | Abstract said no algorithm beat random search, without a budget. TPE did at budget 20 (Holm p = 0.015). | Qualified with "at 50 evaluations"; the budget-20 exception is reported in 5.2. |
| Moderate | "Gains halved on test" applies to the tree model (0.42 to 0.22 %), not the ELM (0.74 to 0.49 %). | Scoped to the tree model. |
| Moderate | The statement about 2020 without French load had no result file behind it. | Computed in checks.py; numbers now read from results/review_checks.json. |
| Moderate | "Papers usually vary and report the first" was not supported by a citation. | Reworded. |
