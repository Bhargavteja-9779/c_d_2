# Analysis protocol (written before any model was trained)

## Question
In hyperparameter tuning of day-ahead load, solar and wind forecasters, what changes
out-of-sample error more: the search algorithm or the validation protocol?

## Data
Open Power System Data, `time_series` release 2020-10-06, hourly.
Countries: the four largest by mean load that have load, solar and onshore wind series
with < 1 % missing values: DE, FR, GB (Great Britain), ES. 12 series.
Span 2015-01-01 to 2020-09-30.

## Forecast task
All 24 hours of day D are forecast at the end of day D-1. Inputs: lags >= 24 h,
statistics of earlier days, calendar terms. No weather inputs.

## Splits
Test years 2018 and 2019 (primary), 2020 Jan-Sep (stress set: demand shock).
For test year Y and validation year v = Y-1:
- P1 recent holdout: fit before 1 Nov v, validate Nov-Dec v.
- P2 full-year holdout: fit before 1 Jan v, validate year v.
- P3 rolling origin: four quarterly origins in v, errors pooled.
- P4 shuffled days: random 20 % of all days before Y (temporally leaky reference).
The chosen configuration is refitted on all data before Y and scored once on Y.

## Learners and grids
LightGBM (640 configurations) and an extreme learning machine (360 configurations).
Every configuration is trained for every split, so all optimisers can be replayed
on identical, complete error tables.

## Optimisers
Random search, TPE, PSO, GA, DE, GWO, WOA. Budgets of 20, 50, 100 distinct
evaluations (re-visits are free). 50 seeds (0-49) each.

## Metrics
Primary: nRMSE = RMSE / mean of the series over the data before Y. Secondary: nMAE.

## Hypotheses (primary cell set: 12 series x {2018, 2019}, budget 50, LightGBM)
H1. The spread of test nRMSE across protocols P1-P4 (random search) is larger than the
    spread across the seven optimisers (protocol P2).
H2. No optimiser has lower test nRMSE than random search after Holm correction.
H3. An optimiser's gain over random search is smaller on test data than on validation data.

## Secondary, exploratory
Budget effect; ELM replication; 2020 stress set; top-10 ensemble instead of the single
best configuration (a known technique, not claimed as new).

## Statistics
Unit of analysis: the series (n = 12), averaging over seeds and test years, because
seeds and hours are not independent evidence. Two-sided Wilcoxon signed-rank test,
Holm correction within each family, rank-biserial effect size, bootstrap 95 % CI over
series. Sensitivity check: n = 4 countries is reported descriptively.
