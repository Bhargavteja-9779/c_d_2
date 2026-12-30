---
title: "Optimiser or Validation Window? An Exhaustive-Grid Study of Hyperparameter Tuning for Day-Ahead Load, Solar and Wind Forecasting"
---

::: {custom-style="Author"}
[Author name(s)]\
[Affiliation(s)]\
Corresponding author: [e-mail]
:::

**Abstract:** Metaheuristic hyperparameter tuning is widely used for energy forecasting, while the validation data that steer the search receive less attention. We compare the two sources of variation on day-ahead load, solar and wind forecasting for Germany, France, Great Britain and Spain. Every configuration of a gradient-boosted tree model and of an extreme learning machine was trained under four validation protocols, so that random search, a tree-structured Parzen estimator and five metaheuristics could be replayed on identical error tables with 50 seeds. For the tree model at 50 evaluations, test error varied by 1.67 % across protocols and 0.57 % across algorithms (12 series, Wilcoxon p = 0.003). The protocol effect came almost entirely from a two-month recent hold-out, which raised test error by 1.53 % against a full-year hold-out; without it the two spreads were similar (0.54 % and 0.57 %). At 50 evaluations no algorithm beat random search after correction for multiple testing (mean gains 0.12-0.44 %), and the tree model's validation gains were about halved on test data. The extreme learning machine showed no overall difference between the two factors: the algorithm mattered more for load and the protocol more for solar and wind. For gradient-boosted trees, a validation window covering a full year is a more useful default than a more elaborate optimiser.

**Keywords:** hyperparameter optimisation; metaheuristics; random search; time-series validation; load forecasting; solar forecasting; wind forecasting; extreme learning machine.

# 1. Introduction

Short-term forecasts of electricity demand, solar generation and wind generation feed unit commitment, reserve sizing and market bidding, and data-driven models are now routine for all three \[1, 2\]. Such models have hyperparameters, and tuning them with population-based metaheuristics such as particle swarm optimisation (PSO), genetic algorithms (GA), differential evolution (DE), the grey wolf optimiser (GWO) or the whale optimisation algorithm (WOA) is a common theme in the load forecasting literature \[3\].

A tuning run has two parts. A *search algorithm* proposes configurations, and a *validation protocol* decides what "better" means by scoring each proposal on data held out from fitting. Comparisons of tuning methods typically vary the first and hold the second fixed, although for time series the design of the hold-out is known to affect how well performance is estimated \[4, 5, 6, 7\]. The practical question for an engineer with limited time is which of the two deserves the effort.

We answer it with complete error tables. Every configuration of two learners, gradient-boosted trees \[8\] and an extreme learning machine (ELM) \[9\], is trained on every validation split and on every test refit for twelve European series. Any search algorithm can then be replayed against the same table, with the exact optimum known and no difference between algorithms attributable to training noise or unequal budgets. The contributions are:

1. A matched-budget comparison of random search, a tree-structured Parzen estimator (TPE) and five metaheuristics on day-ahead load, solar and wind forecasting for four countries, with 50 seeds per cell.
2. A direct, paired comparison of two sources of variation in out-of-sample error: the choice of search algorithm and the choice of validation protocol.
3. A decomposition of the error of a tuned model into what the search missed and what validation itself cannot see, computed exactly from the full grid.

The learners and the search algorithms are all established methods; no new optimiser is proposed. The contribution is the controlled evidence on where tuning effort pays off.

The research questions are: **RQ1** How large is the difference between search algorithms at equal budget, on validation and on test data? **RQ2** How large is the difference between validation protocols, compared with RQ1? **RQ3** Do the answers hold across learners, budgets, years and a demand shock? **RQ4** What does each choice cost, and where do the remaining errors occur?

# 2. Related work

**Metaheuristic tuning of energy forecasters.** A systematic review documents wide use of metaheuristics for tuning load forecasting models \[3\]. The closest study to ours compared seven optimisers, including random search, for one-hour-ahead solar irradiance forecasting with deep networks at one site with 30 paired seeds \[10\]. It found that with a low-fidelity objective no pair of optimisers differed significantly, and that with a higher-fidelity objective guided methods gained a small amount over random search. We differ in three respects: the validation *protocol* is treated as an experimental factor and compared with the optimiser; the grids are exhaustive, so the validation optimum and the test optimum are both known; and the evaluation covers day-ahead load, solar and wind series from four countries over several test years.

**Search algorithms.** Random search is a strong baseline for hyperparameter optimisation because few hyperparameters usually matter \[11\]. Model-based methods such as TPE \[12, 13\] use past evaluations to propose new ones. Several metaphor-based metaheuristics, GWO and WOA among them, have been criticised as restatements of earlier ideas with weak novelty \[14, 15\]. We include them because they are widely used, not as an endorsement.

**Validation and over-tuning.** Selecting on a finite validation set biases the selected score \[16\]. Schneider *et al.* term the resulting loss of generalisation *over-tuning* \[17\], and Nagler *et al.* show that reshuffling resampling splits during tuning can reduce it on independent data \[18\]. For forecasting, random splits mix past and future observations; cross-validation can still be valid for purely autoregressive models with uncorrelated errors \[19\], but temporal hold-outs are otherwise recommended \[4, 7\], and leakage through splitting is a recognised cause of irreproducible results \[20\]. Open benchmarks and careful test protocols have been advocated for energy forecasting \[21\]. Tabulated benchmarks, in which all configurations are evaluated once and searches are replayed, are established in automated machine learning \[22\]; we apply the idea to energy forecasting with separate tables per validation protocol.

# 3. Method

## 3.1 Forecasting task and inputs

All 24 hourly values of day $D$ are forecast at the end of day $D-1$ (UTC). The 16 inputs $\mathbf{x}_t$ for hour $t$ are: the values 24, 48, 72, 168 and 336 h earlier; the mean, minimum and maximum of day $D-1$; the mean of the previous seven days; the same-hour mean of the previous seven days; sine and cosine of local hour and of day of year; day of week; and a weekend flag. No input uses day $D$ or later, which an automated test verifies. Weather forecasts are deliberately not used (Section 7). Figure 1 summarises the study.

![Figure 1. Design of the study.](figures/fig1_workflow.png){width=6.3in}

## 3.2 Validation protocols

For test year $Y$ let $v = Y-1$. A protocol $p$ is a set of fit/validate pairs $(\mathcal{T}_k, \mathcal{V}_k)$ drawn only from data before $Y$ (Figure 2):

- **P1, recent hold-out:** fit before November of year $v$; validate on November and December.
- **P2, full-year hold-out:** fit before year $v$; validate on year $v$.
- **P3, rolling origin:** four quarterly origins in year $v$, each fitted on all earlier data; errors are pooled.
- **P4, shuffled days:** a random 20 % of all days before $Y$ form the validation set and the remaining days are used for fitting. This protocol leaks temporal context and is included because random splitting is still met in practice.

![Figure 2. Data used for fitting and validation by each protocol (test year 2019). P4 is drawn schematically.](figures/fig2_protocols.png){width=6.1in}

The validation error of configuration $\theta$ under protocol $p$ is

$$E_p(\theta) = \frac{1}{\bar{y}_Y}\sqrt{\frac{\sum_k \sum_{t\in\mathcal{V}_k} \left(y_t - f^{(k)}_{\theta}(\mathbf{x}_t)\right)^2}{\sum_k |\mathcal{V}_k|}}$$

where $f^{(k)}_{\theta}$ is fitted on $\mathcal{T}_k$ and $\bar{y}_Y$ is the mean of the series before year $Y$. The test error $E^{\star}(\theta)$ is the same normalised root-mean-square error (nRMSE) on year $Y$ for the model refitted on all data before $Y$. All four protocols therefore select a configuration for the *same* refit and are scored on the same hours.

## 3.3 Learners and grids

**LightGBM** \[8\] with squared-error loss on the standardised target: learning rate {0.02, 0.05, 0.1, 0.2}, number of leaves {7, 15, 31, 63}, minimum samples per leaf {5, 20, 80, 320}, feature fraction {0.6, 1.0} and boosting rounds {25, 50, 100, 200, 400}, giving 640 configurations.

**ELM** \[9\]: a hidden layer of $L$ random tanh units followed by ridge-regression output weights,

$$\mathbf{H} = \tanh\left(\frac{2s}{\sqrt{d}}\,\mathbf{Z}\mathbf{W} + \mathbf{b}\right), \qquad \boldsymbol{\beta} = \left(\frac{\tilde{\mathbf{H}}^{\top}\tilde{\mathbf{H}}}{n} + \lambda\mathbf{I}\right)^{-1}\frac{\tilde{\mathbf{H}}^{\top}\tilde{\mathbf{t}}}{n}$$

with $\mathbf{Z}$ the standardised inputs ($n$ rows, $d=16$), $W_{ij}\sim\mathcal{N}(0,1)$, $b_j\sim\mathcal{U}(-1,1)$, and tildes denoting column centring. The grid is $L$ ∈ {50, 100, 200, 400, 800}, input scale $s$ ∈ {0.03, 0.1, 0.2, 0.3, 0.5, 1, 2, 3} and $\lambda$ ∈ {10^-6^, 10^-5^, …, 10^2^}, giving 360 configurations. The random weights are fixed by seed for each $L$, and standardised inputs are clipped to ±5 (Section 4.4).

## 3.4 Search algorithms

The algorithms are random search without replacement, TPE as implemented in Optuna \[13\] with default settings, PSO \[23\] (inertia 0.729, both acceleration coefficients 1.494), GA \[24\] (tournament of two, uniform crossover with probability 0.9, mutation probability $1/d$, one elite), DE/rand/1/bin \[25\] ($F=0.5$, $CR=0.9$), GWO \[26\] and WOA \[27\]. Population methods use 10 individuals, operate in the unit hypercube and round positions to the nearest grid level. The budget $B$ counts *distinct* configurations, so re-visits are free. Population methods that stall (100 consecutive re-visits) are restarted with their evaluation memory kept, so that all methods use exactly $B$ evaluations. The reported configuration is the one with the lowest $E_p$ among those evaluated, $\hat{\theta}$.

## 3.5 Decomposition

Let $\theta_p = \arg\min_{\theta} E_p(\theta)$ be the exhaustive validation optimum and $E^{\star}_{\min} = \min_{\theta}E^{\star}(\theta)$. Then

$$E^{\star}(\hat{\theta}) - E^{\star}_{\min} = \left[E^{\star}(\hat{\theta}) - E^{\star}(\theta_p)\right] + \left[E^{\star}(\theta_p) - E^{\star}_{\min}\right]$$

The first bracket is the *search shortfall* and the second the *selection gap*. A better search algorithm can only reduce the first term, which may even be negative. The second term remains after exhaustive search and depends on the protocol. $E^{\star}_{\min}$ uses test labels and serves only as a diagnostic.

# 4. Experimental setup

## 4.1 Data

The data are the hourly `time_series` package of Open Power System Data, release 2020-10-06 \[28, 29\], which compiles ENTSO-E Transparency figures. We take load, solar generation and onshore wind generation for the four countries with the largest mean load that have all three series with under 1 % missing values: Germany (DE), France (FR), Great Britain (GB) and Spain (ES), from 1 January 2015 to 30 September 2020 (Table 1). Gaps in inputs are filled from the same hour of an earlier day; hours with a missing target are dropped from fitting and scoring.

Test years 2018 and 2019 form the primary evaluation. January to September 2020, which includes the pandemic demand shock, is a separate stress set.

## 4.2 Hypotheses and statistics

The hypotheses were written down before any model was trained. **H1:** the spread of test nRMSE across the four protocols (random search) exceeds the spread across the seven algorithms (protocol P2). **H2:** no algorithm has a lower test nRMSE than random search. **H3:** the gain of the guided algorithms over random search is smaller on test than on validation data. The primary setting is LightGBM, $B=50$, 2018 and 2019.

Hours and seeds are not independent pieces of evidence, so the unit of analysis is the series ($n=12$). Results are averaged over seeds and test years within a series. Paired two-sided Wilcoxon signed-rank tests \[30, 31\] are reported with Holm correction within each family, the rank-biserial correlation as effect size and bootstrap 95 % confidence intervals. Series from one country share weather and demand conditions, so the $p$-values should be read as descriptive of these series rather than of all power systems. The spread of a factor is the maximum minus the minimum of its mean test errors, as a percentage of the P2 random-search error. Because the optimiser spread is taken over seven levels and the protocol spread over four, H1 is tested in the harder direction.

::: {custom-style="Table Caption"}
**Table 1.** Series used, 1 January 2015 to 30 September 2020.
:::

| Country | Series | Hours | Missing (%) | Mean (GW) | Std. dev. (GW) |
|-------|------|-----|-----------|---------|--------------|
| DE | load | 50400 | 0.00 | 55.49 | 10.02 |
| DE | solar | 50400 | 0.20 | 4.57 | 6.94 |
| DE | wind | 50400 | 0.14 | 9.58 | 7.99 |
| FR | load | 50400 | 0.09 | 53.25 | 11.68 |
| FR | solar | 50400 | 0.03 | 1.11 | 1.56 |
| FR | wind | 50400 | 0.01 | 2.95 | 2.28 |
| GB | load | 50400 | 0.01 | 34.92 | 7.89 |
| GB | solar | 50400 | 0.11 | 1.18 | 1.82 |
| GB | wind | 50400 | 0.08 | 2.61 | 1.62 |
| ES | load | 50400 | 0.04 | 28.44 | 4.63 |
| ES | solar | 50400 | 0.03 | 1.61 | 1.97 |
| ES | wind | 50400 | 0.03 | 5.56 | 3.27 |


## 4.3 Reference models and implementation

References are 24 h and 168 h persistence, ridge regression (penalty 1), LightGBM with default settings and a two-layer multilayer perceptron (64, 64 units) whose L2 penalty and number of epochs are chosen on the P2 year, averaged over five seeds. All are refitted on all data before each test year. Experiments ran on four CPU cores without a GPU, in Python with LightGBM 4.7, scikit-learn 1.10, Optuna 5.1 and SciPy 1.18.

## 4.4 Changes to the protocol

Three changes are reported openly. (i) Before any result, the restart rule of Section 3.4 was added because DE, GWO and WOA otherwise left part of the budget unused. (ii) The first full run showed ELM predictions of 23.8 GW for French solar generation. French solar data contain non-zero night values in summer 2018; an input that is almost constant in training then lay far outside its usual range and saturated the network. Inputs to the ELM, ridge and perceptron models are therefore clipped to ±5 training standard deviations, the perceptron is tuned, and those results were recomputed. LightGBM results did not change. (iii) The window-length ablation, the leave-one-series-out and per-type breakdowns, the ensemble comparison by protocol and the exhaustive-versus-random comparison and the robustness checks of Section 5.4 were added after the first results and are exploratory.

# 5. Results

## 5.1 Forecast accuracy

Table 2 places the tuned models. For load, tuned LightGBM has the lowest error (4.36 % nRMSE against 4.38 % for the tuned perceptron and 5.75 % for ridge regression), and tuning improves it from 4.47 % with default settings. Solar and wind are a different case: without weather inputs ridge regression, the perceptron and the ELM match or beat LightGBM. The solar and wind series are therefore useful for studying how tuning behaves, not as evidence that tuned trees are the best forecaster for them.

::: {custom-style="Table Caption"}
**Table 2.** Test accuracy, mean of 2018 and 2019 over the four countries (nRMSE / nMAE, %). Tuned models: random search, budget 50.
:::

| Model | Load nRMSE / nMAE (%) | Solar nRMSE / nMAE (%) | Wind nRMSE / nMAE (%) |
|----------------------------|--------------|--------------|--------------|
| Persistence (24 h) | 9.99 / 6.51 | 56.68 / 27.33 | 79.78 / 58.96 |
| Persistence (168 h) | 8.55 / 5.46 | 76.35 / 38.23 | 107.37 / 80.81 |
| Ridge regression | 5.75 / 3.95 | 50.08 / 28.57 | 63.29 / 48.18 |
| MLP (64, 64), tuned, 5 seeds | 4.38 / 2.74 | 50.32 / 27.17 | 63.66 / 48.11 |
| LightGBM, default | 4.47 / 2.82 | 53.50 / 27.88 | 65.93 / 49.50 |
| ELM, tuned (P2) | 4.45 / 2.80 | 50.74 / 28.52 | 63.21 / 47.97 |
| ELM, tuned (P3) | 4.45 / 2.80 | 50.69 / 28.46 | 63.26 / 48.01 |
| LightGBM, tuned (P2) | 4.36 / 2.73 | 51.51 / 27.30 | 64.65 / 49.03 |
| LightGBM, tuned (P3) | 4.37 / 2.74 | 51.50 / 27.26 | 64.58 / 48.94 |


## 5.2 RQ1: search algorithms

Every guided algorithm reached a lower validation error than random search (Figure 3). On test data the mean advantage of the LightGBM search was 0.12-0.44 % and none was significant after Holm correction (smallest adjusted p = 0.313), so H2 is not rejected at the primary budget. This is not proof of equivalence. Several unadjusted confidence intervals exclude zero in favour of the guided methods, the largest being TPE at -0.44 % [-0.85, -0.10], and at a budget of 20 TPE did beat random search (-0.55 %, adjusted p = 0.015). The effect exists but is small. For the ELM no algorithm differed significantly either (smallest adjusted p = 1.000).

H3 is supported in the primary setting: the average gain of 0.42 % in validation fell to 0.22 % on test data (p = 0.016; smaller on 10 of 12 series). The same holds for the ELM (0.74 % to 0.49 %, p = 0.021). The shrinkage was not significant at budgets of 20 (p = 0.233) or 100 (p = 0.339) or in 2020 (p = 0.301). Raising the budget from 20 to 100 lowered validation error by 1.06 % and test error by 0.68 % for LightGBM (Figure 4).

::: {custom-style="Table Caption"}
**Table 3.** Search algorithms against random search (protocol P2, budget 50). Negative test differences favour the algorithm; positive gains are error reductions.
:::

| Optimiser | LightGBM: test nRMSE vs RS (%) [95 % CI] | LightGBM: Holm p | LightGBM: gain val / test (%) | ELM: test nRMSE vs RS (%) [95 % CI] | ELM: Holm p | ELM: gain val / test (%) |
|---------|--------------------|--------------|--------------|--------------------|-----------|--------------|
| TPE | -0.44 [-0.85, -0.10] | 0.313 | 0.67 / 0.44 | -0.89 [-1.69, -0.21] | 1.000 | 1.03 / 0.89 |
| PSO | -0.28 [-0.61, -0.03] | 0.439 | 0.54 / 0.28 | -0.69 [-1.48, -0.01] | 1.000 | 0.96 / 0.69 |
| GA | -0.17 [-0.34, -0.01] | 0.454 | 0.38 / 0.17 | -0.34 [-0.68, -0.04] | 1.000 | 0.39 / 0.34 |
| DE | -0.12 [-0.29, +0.03] | 0.467 | 0.32 / 0.12 | -0.43 [-0.94, -0.00] | 1.000 | 0.63 / 0.43 |
| GWO | -0.19 [-0.43, +0.01] | 0.467 | 0.35 / 0.19 | -0.63 [-1.25, -0.09] | 1.000 | 0.76 / 0.63 |
| WOA | -0.15 [-0.30, -0.03] | 0.386 | 0.28 / 0.15 | +0.07 [-0.88, +1.42] | 1.000 | 0.68 / -0.07 |


![Figure 3. Mean gain of each guided algorithm over random search on validation and on test data (budget 50, protocol P2, 2018-2019).](figures/fig4_gains.png){width=6.1in}

![Figure 4. Effect of the evaluation budget, averaged over algorithms and series (protocol P2).](figures/fig5_budget.png){width=6.1in}

## 5.3 RQ2: validation protocols

Across the four protocols the LightGBM test error varied by 1.67 % on average, against 0.57 % across the seven algorithms; the protocol spread was larger for 11 of 12 series (Figure 5; mean difference 1.11 %, 95 % CI [0.59, 1.63], p = 0.003, rank-biserial r = 0.90). H1 is supported for this learner.

![Figure 5. Spread of test nRMSE across validation protocols and across search algorithms for each series. One ELM bar is cut at 10 %; its value is printed.](figures/fig3_spread.png){width=6.2in}

Table 4 shows where the spread comes from. The two-month recent hold-out (P1) was worse than the full-year hold-out on all 12 series. Shuffled days (P4) were slightly worse, and rolling origin (P3) was indistinguishable from the full-year hold-out although it needs four times as many fits. Removing P1 leaves a protocol spread of 0.54 %, no larger than the optimiser spread (p = 0.970), and between P2 and P3 alone it is only 0.20 %. The finding is therefore specific: a short validation window is costly, whereas the choice among year-long temporal protocols is not.

::: {custom-style="Table Caption"}
**Table 4.** Validation protocols (random search, budget 50; 2018-2019). Spearman correlation and selection gap use the whole grid.
:::

| Learner | Protocol | Test nRMSE vs P2 (%) [95 % CI] | Holm p | Spearman (val, test) | Selection gap (%) |
|--------|--------------------|--------------------|------|--------------|--------------|
| LightGBM | P1 recent holdout | +1.53 [+0.98, +2.20] | 0.001 | 0.799 | 3.55 |
| LightGBM | P2 full-year holdout | reference | - | 0.890 | 1.46 |
| LightGBM | P3 rolling origin | +0.00 [-0.15, +0.20] | 0.233 | 0.904 | 1.73 |
| LightGBM | P4 shuffled days | +0.38 [+0.18, +0.62] | 0.007 | 0.858 | 2.10 |
| ELM | P1 recent holdout | +3.41 [+0.14, +9.40] | 0.103 | 0.914 | 10.17 |
| ELM | P2 full-year holdout | reference | - | 0.951 | 1.59 |
| ELM | P3 rolling origin | -0.03 [-0.11, +0.09] | 0.259 | 0.952 | 1.41 |
| ELM | P4 shuffled days | +0.26 [-0.17, +0.72] | 0.380 | 0.950 | 2.84 |


The same ordering appears after exhaustive search (Figure 6): the selection gap was 1.46 % for P2 and 3.55 % for P1. No search algorithm can remove this part of the error. Searching the whole grid instead of 50 points changed P2 test error by -0.55 % (p = 0.064).

![Figure 6. Selection gap: excess test error of the exhaustive validation optimum over the best configuration on test data.](figures/fig6_selection_gap.png){width=5.9in}

![Figure 7. Validation and test nRMSE of all 640 LightGBM configurations for the series with median rank agreement under P2. Star: configuration selected by the protocol; dotted line: best test error in the grid.](figures/fig7_val_test.png){width=6.3in}

**Length or season?** P1 is both short and placed in November and December. To separate the two, the full-year hold-out models were re-scored on shorter windows of the same validation year, so that training data did not change (Table 5, Figure 8). For LightGBM in 2019 the penalty relative to 12 months was 2.43 % for two months, 1.77 % for three and 0.75 % for six, and every one of the six two-month positions carried a penalty. Window length, not the particular season, is the main cause. The ELM shows the same direction with smaller and less regular penalties.

::: {custom-style="Table Caption"}
**Table 5.** Test error of a shorter validation window relative to a 12-month window, training data fixed.
:::

| Setting | 2 months: mean / median (%) | 3 months: mean / median (%) | 6 months: mean / median (%) | p (2 vs 12 months) |
|-------------------|--------------|--------------|--------------|--------------|
| LightGBM, test 2019 | +2.43 / +1.92 | +1.77 / +1.47 | +0.75 / +0.63 | <0.001 |
| ELM, test 2019 | +0.98 / +1.30 | +0.59 / +0.38 | +0.08 / -0.05 | 0.027 |
| LightGBM, test 2020 | +1.67 / +1.55 | +1.08 / +1.27 | +0.50 / +0.06 | 0.021 |
| ELM, test 2020 | +2.49 / +1.60 | +2.50 / +1.12 | +0.25 / +0.06 | 0.151 |


![Figure 8. Test-error penalty of short validation windows with the training data held fixed (test year 2019).](figures/fig9_windows.png){width=6.1in}

## 5.4 RQ3: robustness

Table 6 repeats the comparison in other settings. For LightGBM the protocol spread exceeded the optimiser spread at every budget, in each test year and in the 2020 stress period. Leaving out any one series kept the ratio of the two between 2.6 and 3.4. By series type the protocol and optimiser spreads were 1.80 % and 1.27 % for load, 2.04 % and 0.29 % for solar, and 1.18 % and 0.15 % for wind. In 2020 the French load series contains a reading of 158 GW, far above its other values; without that series the spreads are 2.51 % and 0.83 %. The result also does not depend on which factor is held fixed: the protocol spread was 1.47-1.89 % under each of the seven algorithms, and the optimiser spread 0.45-0.79 % under each of the four protocols. It held in both halves of the seeds and in 4 of 4 countries when series were grouped by country (ELM: 2 of 4).

::: {custom-style="Table Caption"}
**Table 6.** Mean spread of test nRMSE across protocols and across algorithms in each setting.
:::

| Setting | Protocol spread (%) | Temporal protocols only (%) | Optimiser spread (%) | Series with protocol > optimiser | p |
|----------------------------------------|--------------|--------------|--------------|--------------|-----|
| LightGBM, 2018-2019, budget 50 (primary) | 1.67 | 1.63 | 0.57 | 11/12 | 0.003 |
| LightGBM, budget 20 | 1.26 | 1.24 | 0.65 | 10/12 | 0.027 |
| LightGBM, budget 100 | 1.76 | 1.70 | 0.52 | 10/12 | 0.002 |
| LightGBM, 2018 only | 2.15 | 1.91 | 0.67 | 11/12 | 0.005 |
| LightGBM, 2019 only | 1.57 | 1.48 | 0.71 | 9/12 | 0.009 |
| LightGBM, 2020 (stress) | 2.36 | 2.18 | 0.80 | 10/12 | 0.009 |
| ELM, 2018-2019 | 3.84 | 3.65 | 1.57 | 9/12 | 0.470 |
| ELM, 2020 (stress) | 6.09 | 4.76 | 4.20 | 9/12 | 0.176 |


The ELM does **not** replicate H1 as a general statement. Its mean spreads were 3.84 % (protocol) and 1.57 % (algorithm) with p = 0.470, and the mean is driven by French solar; leaving that series out makes the two almost equal (ratio 1.01). For load the algorithm mattered more (2.36 % against 0.51 %), while for solar and wind the protocol did (wind: 1.13 % against 0.22 %). Which factor deserves attention thus depends on the learner and the series.

The random seed of the search accounted for 69 % of the within-series variance of LightGBM test error, the protocol for 28 % and the algorithm for 1.6 % (ELM: 61, 32 and 5.5 %). Two tuning runs that differ only in seed can differ by more than two algorithms do on average, so single-run comparisons of optimisers are unreliable. Removing the restart rule changed mean test error of the population methods by less than 0.08 % for LightGBM, although GWO and WOA then used only about 33 of 50 evaluations.

## 5.5 RQ4: cost and remaining errors

The algorithms differ little in cost relative to model fitting (Table 7): TPE adds about 0.11 s per 50 evaluations and the others a few milliseconds. The full LightGBM grid takes about 98 s per split on one thread. A cheaper improvement than any algorithm was to average the forecasts of the ten best configurations found by random search, a known ensemble-selection idea \[32\] that needs no extra training: it lowered LightGBM test error on all 12 series under P2 (mean 0.71 %, p < 0.001). It did not help the ELM significantly (p = 0.850).

::: {custom-style="Table Caption"}
**Table 7.** Cost on one CPU thread (DE load, training data before 2019).
:::

| Item | Seconds |
|----------------------------------------|----------|
| LightGBM, full grid (640 configurations), one split | 98 |
| ELM, full grid (360 configurations), one split | 10 |
| RS: search overhead for 50 evaluations (no model fitting) | 0.0001 |
| TPE: search overhead for 50 evaluations (no model fitting) | 0.1052 |
| PSO: search overhead for 50 evaluations (no model fitting) | 0.0008 |
| GA: search overhead for 50 evaluations (no model fitting) | 0.0011 |
| DE: search overhead for 50 evaluations (no model fitting) | 0.0019 |
| GWO: search overhead for 50 evaluations (no model fitting) | 0.0018 |
| WOA: search overhead for 50 evaluations (no model fitting) | 0.0028 |
| Model fits per configuration: P1, P2, P4 / P3 | 1 / 4 fits |


Errors are concentrated where inputs carry little information (Figure 9). Load error is lowest at night; wind error is high at all hours and highest in winter months; solar error relative to mean generation peaks around midday. Solar and wind forecasts are also biased low for most series, which is consistent with installed capacity growing after the training period.

![Figure 9. nRMSE by month and by hour of day for the exhaustive P2 LightGBM choice (2018-2019).](figures/fig8_errors.png){width=6.1in}

# 6. Discussion

**What should a practitioner change?** For the tree model, the order of priority suggested by these data is: (1) validate on a window of at least a year, or on several origins that together cover a year; (2) average the best few configurations instead of keeping only one; (3) only then consider the search algorithm, where TPE gave the largest, still small, gain. Random search is a defensible default, in line with \[11\].

**Relation to earlier work.** The near-absence of an optimiser effect agrees with the single-site solar study \[10\], including the observation that the seed explains more variance than the algorithm. Our results add that the validation window is a further factor that such comparisons should report, and that validation-set gains of guided search partly disappear on later data, which is the over-tuning described in \[17\]. They also qualify it: the ELM results show that on a rugged response surface the algorithm can matter more than the protocol.

**Scope of the finding.** That a two-month window selects less reliably than a twelve-month one is expected in direction. What the complete tables add is its size relative to the choice of optimiser, and the observation that a second year-long temporal design bought nothing for four times the fits. For grids of this size the optimiser question can also be avoided altogether, since evaluating every configuration took under two minutes per split.

**For comparative studies.** A new optimiser that reports an improvement of a fraction of a percent from one validation split and one seed is within the variation measured here. Matched budgets, several seeds, a stated validation window and a comparison with random search would make such claims testable.

# 7. Limitations

- No weather forecasts are used. This limits solar and wind skill, and the ranking of factors could change with informative weather inputs.
- Two learners, grids of 360 and 640 points and at most five dimensions. In larger or continuous search spaces, or with deep networks, guided search may gain much more.
- Metaheuristics operate on a rounded grid with default control parameters; tuned or newer variants were not tested.
- Twelve series from four European countries, not independent of one another; the *p*-values are descriptive.
- Inputs assume that all data of day $D-1$ are available when day $D$ is forecast, which is optimistic for real-time publication delays.
- The data contain reporting artefacts (Sections 4.4 and 5.4) that were not corrected.
- The window ablation and several breakdowns were defined after seeing the first results.

# 8. Conclusion

With complete error tables for twelve energy series, the validation window mattered more than the search algorithm for gradient-boosted trees, mainly because a two-month recent hold-out selected clearly worse configurations. Among year-long temporal protocols and among the seven algorithms the differences were small, and the random seed outweighed both. For the extreme learning machine neither factor dominated. Future work should repeat the analysis with archived weather forecasts, deep forecasters and continuous search spaces.

# Declarations {-}

**Consent for publication.** Not applicable.

**Availability of data and materials.** The data are publicly available from Open Power System Data \[28\]. Code, configuration and result files are available from the corresponding author. [Add a public repository link before submission.]

**Funding.** [State funding source, or "None".]

**Conflict of interest.** The authors declare no conflict of interest. [Authors to confirm.]

**Use of AI tools.** An AI assistant (Claude Code, Anthropic) was used to design and implement the experiments, run the analysis and draft the manuscript. [Authors: keep this statement, adapt it to the publisher's policy, and confirm that you have checked the work and take responsibility for it.]

**Acknowledgements.** [Optional.]

# References {-}

::: {custom-style="Bibliography"}
\[1\] T. Hong and S. Fan, "Probabilistic electric load forecasting: A tutorial review," *Int. J. Forecast.*, vol. 32, no. 3, pp. 914-938, 2016. doi: 10.1016/j.ijforecast.2015.11.011.
:::

::: {custom-style="Bibliography"}
\[2\] T. Hong, P. Pinson, S. Fan, H. Zareipour, A. Troccoli, and R. J. Hyndman, "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond," *Int. J. Forecast.*, vol. 32, no. 3, pp. 896-913, 2016. doi: 10.1016/j.ijforecast.2016.02.001.
:::

::: {custom-style="Bibliography"}
\[3\] U. Mumtahina, S. Alahakoon, and P. Wolfs, "Hyperparameter tuning of load-forecasting models using metaheuristic optimization algorithms: A systematic review," *Mathematics*, vol. 12, no. 21, art. 3353, 2024. doi: 10.3390/math12213353.
:::

::: {custom-style="Bibliography"}
\[4\] L. J. Tashman, "Out-of-sample tests of forecasting accuracy: An analysis and review," *Int. J. Forecast.*, vol. 16, no. 4, pp. 437-450, 2000. doi: 10.1016/S0169-2070(00)00065-0.
:::

::: {custom-style="Bibliography"}
\[5\] C. Bergmeir and J. M. Benítez, "On the use of cross-validation for time series predictor evaluation," *Inf. Sci.*, vol. 191, pp. 192-213, 2012. doi: 10.1016/j.ins.2011.12.028.
:::

::: {custom-style="Bibliography"}
\[6\] V. Cerqueira, L. Torgo, and I. Mozetič, "Evaluating time series forecasting models: An empirical study on performance estimation methods," *Mach. Learn.*, vol. 109, pp. 1997-2028, 2020. doi: 10.1007/s10994-020-05910-7.
:::

::: {custom-style="Bibliography"}
\[7\] H. Hewamalage, K. Ackermann, and C. Bergmeir, "Forecast evaluation for data scientists: Common pitfalls and best practices," *Data Min. Knowl. Discov.*, vol. 37, no. 2, pp. 788-832, 2023. doi: 10.1007/s10618-022-00894-5.
:::

::: {custom-style="Bibliography"}
\[8\] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30*, 2017.
:::

::: {custom-style="Bibliography"}
\[9\] G.-B. Huang, Q.-Y. Zhu, and C.-K. Siew, "Extreme learning machine: Theory and applications," *Neurocomputing*, vol. 70, no. 1-3, pp. 489-501, 2006. doi: 10.1016/j.neucom.2005.12.126.
:::

::: {custom-style="Bibliography"}
\[10\] S. A. Pérez-Rodríguez *et al.*, "Comparative benchmark of metaheuristic and model-based hyperparameter optimization for deep learning models in global solar irradiance forecasting," *Algorithms*, vol. 19, no. 11, art. 929, 2026. doi: 10.3390/a19110929.
:::

::: {custom-style="Bibliography"}
\[11\] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *J. Mach. Learn. Res.*, vol. 13, pp. 281-305, 2012.
:::

::: {custom-style="Bibliography"}
\[12\] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in *Advances in Neural Information Processing Systems 24*, 2011.
:::

::: {custom-style="Bibliography"}
\[13\] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2019, pp. 2623-2631. doi: 10.1145/3292500.3330701.
:::

::: {custom-style="Bibliography"}
\[14\] K. Sörensen, "Metaheuristics: The metaphor exposed," *Int. Trans. Oper. Res.*, vol. 22, no. 1, pp. 3-18, 2015. doi: 10.1111/itor.12001.
:::

::: {custom-style="Bibliography"}
\[15\] C. L. Camacho-Villalón, M. Dorigo, and T. Stützle, "Exposing the grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms: Six misleading optimization techniques inspired by bestial metaphors," *Int. Trans. Oper. Res.*, vol. 30, no. 6, pp. 2945-2971, 2023. doi: 10.1111/itor.13176.
:::

::: {custom-style="Bibliography"}
\[16\] G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," *J. Mach. Learn. Res.*, vol. 11, pp. 2079-2107, 2010.
:::

::: {custom-style="Bibliography"}
\[17\] L. Schneider, B. Bischl, and M. Feurer, "Overtuning in hyperparameter optimization," in *Proc. 4th Int. Conf. Automated Machine Learning (AutoML)*, 2025. arXiv:2506.19540.
:::

::: {custom-style="Bibliography"}
\[18\] T. Nagler, L. Schneider, B. Bischl, and M. Feurer, "Reshuffling resampling splits can improve generalization of hyperparameter optimization," in *Advances in Neural Information Processing Systems 37*, 2024. arXiv:2405.15393.
:::

::: {custom-style="Bibliography"}
\[19\] C. Bergmeir, R. J. Hyndman, and B. Koo, "A note on the validity of cross-validation for evaluating autoregressive time series prediction," *Comput. Stat. Data Anal.*, vol. 120, pp. 70-83, 2018. doi: 10.1016/j.csda.2017.11.003.
:::

::: {custom-style="Bibliography"}
\[20\] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, art. 100804, 2023. doi: 10.1016/j.patter.2023.100804.
:::

::: {custom-style="Bibliography"}
\[21\] J. Lago, G. Marcjasz, B. De Schutter, and R. Weron, "Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark," *Appl. Energy*, vol. 293, art. 116983, 2021. doi: 10.1016/j.apenergy.2021.116983.
:::

::: {custom-style="Bibliography"}
\[22\] A. Klein and F. Hutter, "Tabular benchmarks for joint architecture and hyperparameter optimization," arXiv:1905.04970, 2019.
:::

::: {custom-style="Bibliography"}
\[23\] J. Kennedy and R. Eberhart, "Particle swarm optimization," in *Proc. Int. Conf. Neural Networks (ICNN)*, 1995, vol. 4, pp. 1942-1948. doi: 10.1109/ICNN.1995.488968.
:::

::: {custom-style="Bibliography"}
\[24\] J. H. Holland, *Adaptation in Natural and Artificial Systems*. Cambridge, MA: MIT Press, 1992. doi: 10.7551/mitpress/1090.001.0001.
:::

::: {custom-style="Bibliography"}
\[25\] R. Storn and K. Price, "Differential evolution: A simple and efficient heuristic for global optimization over continuous spaces," *J. Glob. Optim.*, vol. 11, no. 4, pp. 341-359, 1997. doi: 10.1023/A:1008202821328.
:::

::: {custom-style="Bibliography"}
\[26\] S. Mirjalili, S. M. Mirjalili, and A. Lewis, "Grey wolf optimizer," *Adv. Eng. Softw.*, vol. 69, pp. 46-61, 2014. doi: 10.1016/j.advengsoft.2013.12.007.
:::

::: {custom-style="Bibliography"}
\[27\] S. Mirjalili and A. Lewis, "The whale optimization algorithm," *Adv. Eng. Softw.*, vol. 95, pp. 51-67, 2016. doi: 10.1016/j.advengsoft.2016.01.008.
:::

::: {custom-style="Bibliography"}
\[28\] Open Power System Data, "Data package time series, version 2020-10-06," 2020. [Online]. Available: https://data.open-power-system-data.org/time_series/2020-10-06/.
:::

::: {custom-style="Bibliography"}
\[29\] F. Wiese *et al.*, "Open Power System Data: Frictionless data for electricity system modelling," *Appl. Energy*, vol. 236, pp. 401-409, 2019. doi: 10.1016/j.apenergy.2018.11.097.
:::

::: {custom-style="Bibliography"}
\[30\] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80-83, 1945. doi: 10.2307/3001968.
:::

::: {custom-style="Bibliography"}
\[31\] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Mach. Learn. Res.*, vol. 7, pp. 1-30, 2006.
:::

::: {custom-style="Bibliography"}
\[32\] R. Caruana, A. Niculescu-Mizil, G. Crew, and A. Ksikes, "Ensemble selection from libraries of models," in *Proc. 21st Int. Conf. Machine Learning (ICML)*, 2004. doi: 10.1145/1015330.1015432.
:::
