# Protocol for the five extensions

Written and committed on 30 December 2026, **before** any model was trained on the new countries, with
weather inputs, or with the deep network grid. The commit history is the record. The main study
(`PROTOCOL.md`) is unchanged.

## What had already been seen
All main-study results on the 12 original series (DE, FR, GB, ES; load, solar, wind). The selection
rule below was developed on those series (`results/ext_dev.csv`, test years 2019 and 2020). They are
therefore development data for that rule, and no claim about it rests on them. A timing check of the deep network
was run on German load (test year 2019, three trainings), and its errors were seen.

## New data
Eight further countries: BE, CZ, AT, RO, GR, PT, BG, DK. Rule: the next eight countries by mean load
in which load, solar and wind each have under 1 % missing values (onshore wind where reported).
Same inputs, grids, protocols, optimisers, 50 seeds and budgets as the main study. Test years 2018 and
2019; 2020 is not run (computing time).

## E1. Selection rule, confirmed on the new countries
**Month-block bagged ensemble selection (MBES).** Take the 50 configurations of one random search and
their predictions for the validation year. Resample its 12 calendar months with replacement (100 times);
for each resample run greedy forward ensemble selection with replacement (10 steps, Caruana et al.) on
the mean squared error; average the 100 weight vectors. Apply the weights to the refitted models'
test-year predictions.

Development summary (mean change in test nRMSE, negative is better): against the single best
configuration -0.65 to -1.07 % (LightGBM), -0.77 to -1.30 % (ELM); against the plain top-10 average
+0.11 to +0.46 % (LightGBM), -0.22 to -1.47 % (ELM). Rules that favour configurations with steady
monthly errors did not help and were dropped.

Unit: series (n = 24), LightGBM, two-sided Wilcoxon signed-rank test on per-series mean over seeds and
test years.
* C1: spread across validation protocols exceeds spread across optimisers (replicates main H1).
* C2: the two-month hold-out P1 gives higher test error than the full-year hold-out P2.
* C3: no optimiser beats random search after Holm correction over the six (replicates H2).
* C4: MBES gives lower test error than the single best configuration (P2, random search).
* C5: MBES against the plain top-10 average. No direction is claimed; on development data there was
  no gain for LightGBM.

C1, C2, C4 and C5 are Holm-corrected as one family. ELM is a secondary replication. Series within a
country are not independent, so country-level means (n = 8) are reported as a sensitivity check.

## E2. Can validation data say how long the window must be?
From the validation year only, with monthly squared errors of all 640 LightGBM configurations: for each
two-month block W of the windows test, choose the configuration best on W; for each month h outside W,
compare its RMSE in h with that of the configuration best on the other 11 months; average. This is the
*predicted penalty*. The *observed penalty* is the test-year error of the two-month choices against the
12-month choice, as in `windows.py`.
* W1: across the 24 new series (mean of test years 2018, 2019) predicted and observed penalties have a
  positive Spearman correlation.

## E3. Reserve needed for net load
Countries: the eight new ones (confirmatory) and the four original ones (descriptive). Net load is load
minus solar minus wind. The reserve requirement is the 95th percentile of the under-forecast
(upward reserve) plus the 95th percentile of the over-forecast (downward reserve), as % of mean load.
No prices are assumed. Offshore wind is not forecast.
* S1: P1 selection needs more reserve than P2 selection.
* S2: MBES needs less reserve than the single best configuration.
Two-sided Wilcoxon over the eight new countries, test years 2018 and 2019 averaged.

## E4. Weather inputs (original 12 series)
Temperature, solar radiation, wind speed at 50 m and cloud amount for the target hour, from NASA POWER,
averaged over five fixed points per country. These are reanalysis values of the weather that happened,
not forecasts, so the accuracy is an **upper bound**. Test years 2018, 2019.
* M1: protocol spread exceeds optimiser spread (LightGBM).
* M2: P1 gives higher test error than P2.

## E5. Deep network (original 12 series)
Residual network: past 168 hours and target-day calendar to 24 hourly outputs. Grid (160): learning
rate {3e-4, 1e-3, 3e-3, 1e-2}, width {64, 256}, residual blocks {1, 3}, dropout {0, 0.2}, epochs
{5, 10, 20, 40, 80}; one training seed. Same protocols and optimisers. Test years 2018, 2019.
* D1: protocol spread exceeds optimiser spread.
* D2: P1 gives higher test error than P2.
* D3: no optimiser beats random search after Holm correction.

With 160 configurations a budget of 50 covers 31 % of the grid, which limits what D3 can show.

## Change of scope (30 December 2026)
E4 (weather inputs) and E5 (deep network) were **not run**. They were dropped at the author's request, to
keep one six-page paper, before any model was fitted with weather inputs or on the deep grid (apart from
the timing check above). Their code remains in the repository. E1, E2 and E3 go ahead unchanged.

**Update, 09:37 UTC the same day:** the author asked for everything possible by the evening, so E4
(weather inputs) is reinstated, unchanged, to run after the new-country analysis. No model had been
fitted with weather inputs. E5 (deep network) stays dropped for lack of time.

## Reporting
Every hypothesis is reported with its result, whether or not it is supported. Anything added after
seeing results is labelled exploratory.
