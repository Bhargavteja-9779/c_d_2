# Round 3: statistics

> Self-review by the same AI assistant that did the work. It is not independent peer review.

| Severity | Finding | Evidence | Action |
|---|---|---|---|
| Major | A max-minus-min spread could depend on which factor is held fixed. | Protocol spread 1.47-1.89 % under each algorithm; optimiser spread 0.45-0.79 % under each protocol (LightGBM). | Added to 5.4. |
| Moderate | Results could depend on the seeds. | Seeds 0-24 and 25-49 agree (p = 0.007 and 0.003). | Added to 5.4. |
| Moderate | Series within a country are dependent. | Protocol spread larger in 4/4 countries (LightGBM), 2/4 (ELM). | Added; p-values described as descriptive. |
| Moderate (remains) | H2 is a non-rejection with n = 12, not equivalence; no equivalence margin was pre-specified. | Several unadjusted CIs exclude zero. | Stated in 5.2. |
| Minor | H3 is not significant at budgets 20 and 100 or in 2020. | statistics.json | Stated in 5.2. |
