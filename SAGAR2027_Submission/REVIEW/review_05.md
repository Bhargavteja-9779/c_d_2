# Round 5: data validity and generalisation

> Self-review by the same AI assistant that did the work. It is not independent peer review.

| Severity | Finding | Action |
|---|---|---|
| Major (remains) | No weather inputs. Solar and wind skill is low and ridge matches the tuned trees. | Stated in 5.1 and Limitations. Archived forecasts could not be fetched (API daily limit). |
| Moderate | French solar has night values; French load has a 158 GW reading in 2020. | Disclosed; 2020 recomputed without French load. Data left as published. |
| Moderate (remains) | Europe only, 2015-2020, two learners. | Limitations. |
| Moderate | ELM does not replicate H1 overall and reverses it for load. | Stated in the abstract, 5.4 and the conclusion. |
