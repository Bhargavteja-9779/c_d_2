# 1. Introduction

Short-term forecasts of electricity demand, solar generation and wind generation feed unit commitment, reserve sizing and market bidding, and data-driven models are now routine for all three [@hong2016tut; @hong2016gef]. Such models have hyperparameters, and tuning them with population-based metaheuristics such as particle swarm optimisation (PSO), genetic algorithms (GA), differential evolution (DE), the grey wolf optimiser (GWO) or the whale optimisation algorithm (WOA) is a common theme in the load forecasting literature [@mumtahina2024].

A tuning run has two parts. A *search algorithm* proposes configurations, and a *validation protocol* decides what "better" means by scoring each proposal on data held out from fitting. Comparisons of tuning methods typically vary the first and hold the second fixed, although for time series the design of the hold-out is known to affect how well performance is estimated [@tashman2000; @bergmeir2012; @cerqueira2020; @hewamalage2023]. The practical question for an engineer with limited time is which of the two deserves the effort.

We answer it with complete error tables. Every configuration of two learners, gradient-boosted trees [@ke2017] and an extreme learning machine (ELM) [@huang2006], is trained on every validation split and on every test refit for twelve European series. Any search algorithm can then be replayed against the same table, with the exact optimum known and no difference between algorithms attributable to training noise or unequal budgets. The contributions are:

1. A matched-budget comparison of random search, a tree-structured Parzen estimator (TPE) and five metaheuristics on day-ahead load, solar and wind forecasting for four countries, with 50 seeds per cell.
2. A direct, paired comparison of two sources of variation in out-of-sample error: the choice of search algorithm and the choice of validation protocol.
3. A decomposition of the error of a tuned model into what the search missed and what validation itself cannot see, computed exactly from the full grid.

The learners and the search algorithms are all established methods; no new optimiser is proposed. The contribution is the controlled evidence on where tuning effort pays off.

The research questions are: **RQ1** How large is the difference between search algorithms at equal budget, on validation and on test data? **RQ2** How large is the difference between validation protocols, compared with RQ1? **RQ3** Do the answers hold across learners, budgets, years and a demand shock? **RQ4** What does each choice cost, and where do the remaining errors occur?

# 2. Related work

**Metaheuristic tuning of energy forecasters.** A systematic review documents wide use of metaheuristics for tuning load forecasting models [@mumtahina2024]. The closest study to ours compared seven optimisers, including random search, for one-hour-ahead solar irradiance forecasting with deep networks at one site with 30 paired seeds [@perez2026]. It found that with a low-fidelity objective no pair of optimisers differed significantly, and that with a higher-fidelity objective guided methods gained a small amount over random search. We differ in three respects: the validation *protocol* is treated as an experimental factor and compared with the optimiser; the grids are exhaustive, so the validation optimum and the test optimum are both known; and the evaluation covers day-ahead load, solar and wind series from four countries over several test years.

**Search algorithms.** Random search is a strong baseline for hyperparameter optimisation because few hyperparameters usually matter [@bergstra2012]. Model-based methods such as TPE [@bergstra2011; @akiba2019] use past evaluations to propose new ones. Several metaphor-based metaheuristics, GWO and WOA among them, have been criticised as restatements of earlier ideas with weak novelty [@sorensen2015; @camacho2023]. We include them because they are widely used, not as an endorsement.

**Validation and over-tuning.** Selecting on a finite validation set biases the selected score [@cawley2010]. Schneider *et al.* term the resulting loss of generalisation *over-tuning* [@schneider2025], and Nagler *et al.* show that reshuffling resampling splits during tuning can reduce it on independent data [@nagler2024]. For forecasting, random splits mix past and future observations; cross-validation can still be valid for purely autoregressive models with uncorrelated errors [@bergmeir2018], but temporal hold-outs are otherwise recommended [@tashman2000; @hewamalage2023], and leakage through splitting is a recognised cause of irreproducible results [@kapoor2023]. Open benchmarks and careful test protocols have been advocated for energy forecasting [@lago2021]. Tabulated benchmarks, in which all configurations are evaluated once and searches are replayed, are established in automated machine learning [@klein2019]; we apply the idea to energy forecasting with separate tables per validation protocol.

# 3. Method

## 3.1 Forecasting task and inputs

All 24 hourly values of day $D$ are forecast at the end of day $D-1$ (UTC). The 16 inputs $\mathbf{x}_t$ for hour $t$ are: the values 24, 48, 72, 168 and 336 h earlier; the mean, minimum and maximum of day $D-1$; the mean of the previous seven days; the same-hour mean of the previous seven days; sine and cosine of local hour and of day of year; day of week; and a weekend flag. No input uses day $D$ or later, which an automated test verifies. Weather forecasts are deliberately not used (Section 7). Figure {fig:workflow} summarises the study.

{figure:workflow}

## 3.2 Validation protocols

For test year $Y$ let $v = Y-1$. A protocol $p$ is a set of fit/validate pairs $(\mathcal{T}_k, \mathcal{V}_k)$ drawn only from data before $Y$ (Figure {fig:protocols}):

- **P1, recent hold-out:** fit before November of year $v$; validate on November and December.
- **P2, full-year hold-out:** fit before year $v$; validate on year $v$.
- **P3, rolling origin:** four quarterly origins in year $v$, each fitted on all earlier data; errors are pooled.
- **P4, shuffled days:** a random 20 % of all days before $Y$ form the validation set and the remaining days are used for fitting. This protocol leaks temporal context and is included because random splitting is still met in practice.

{figure:protocols}

The validation error of configuration $\theta$ under protocol $p$ is

$$E_p(\theta) = \frac{1}{\bar{y}_Y}\sqrt{\frac{\sum_k \sum_{t\in\mathcal{V}_k} \left(y_t - f^{(k)}_{\theta}(\mathbf{x}_t)\right)^2}{\sum_k |\mathcal{V}_k|}}$$

where $f^{(k)}_{\theta}$ is fitted on $\mathcal{T}_k$ and $\bar{y}_Y$ is the mean of the series before year $Y$. The test error $E^{\star}(\theta)$ is the same normalised root-mean-square error (nRMSE) on year $Y$ for the model refitted on all data before $Y$. All four protocols therefore select a configuration for the *same* refit and are scored on the same hours.

## 3.3 Learners and grids

**LightGBM** [@ke2017] with squared-error loss on the standardised target: learning rate {0.02, 0.05, 0.1, 0.2}, number of leaves {7, 15, 31, 63}, minimum samples per leaf {5, 20, 80, 320}, feature fraction {0.6, 1.0} and boosting rounds {25, 50, 100, 200, 400}, giving 640 configurations.

**ELM** [@huang2006]: a hidden layer of $L$ random tanh units followed by ridge-regression output weights,

$$\mathbf{H} = \tanh\left(\frac{2s}{\sqrt{d}}\,\mathbf{Z}\mathbf{W} + \mathbf{b}\right), \qquad \boldsymbol{\beta} = \left(\frac{\tilde{\mathbf{H}}^{\top}\tilde{\mathbf{H}}}{n} + \lambda\mathbf{I}\right)^{-1}\frac{\tilde{\mathbf{H}}^{\top}\tilde{\mathbf{t}}}{n}$$

with $\mathbf{Z}$ the standardised inputs ($n$ rows, $d=16$), $W_{ij}\sim\mathcal{N}(0,1)$, $b_j\sim\mathcal{U}(-1,1)$, and tildes denoting column centring. The grid is $L$ ∈ {50, 100, 200, 400, 800}, input scale $s$ ∈ {0.03, 0.1, 0.2, 0.3, 0.5, 1, 2, 3} and $\lambda$ ∈ {10^-6^, 10^-5^, …, 10^2^}, giving 360 configurations. The random weights are fixed by seed for each $L$, and standardised inputs are clipped to ±5 (Section 4.4).

## 3.4 Search algorithms

The algorithms are random search without replacement, TPE as implemented in Optuna [@akiba2019] with default settings, PSO [@kennedy1995] (inertia 0.729, both acceleration coefficients 1.494), GA [@holland1992] (tournament of two, uniform crossover with probability 0.9, mutation probability $1/d$, one elite), DE/rand/1/bin [@storn1997] ($F=0.5$, $CR=0.9$), GWO [@mirjalili2014] and WOA [@mirjalili2016]. Population methods use 10 individuals, operate in the unit hypercube and round positions to the nearest grid level. The budget $B$ counts *distinct* configurations, so re-visits are free. Population methods that stall (100 consecutive re-visits) are restarted with their evaluation memory kept, so that all methods use exactly $B$ evaluations. The reported configuration is the one with the lowest $E_p$ among those evaluated, $\hat{\theta}$.

## 3.5 Decomposition

Let $\theta_p = \arg\min_{\theta} E_p(\theta)$ be the exhaustive validation optimum and $E^{\star}_{\min} = \min_{\theta}E^{\star}(\theta)$. Then

$$E^{\star}(\hat{\theta}) - E^{\star}_{\min} = \left[E^{\star}(\hat{\theta}) - E^{\star}(\theta_p)\right] + \left[E^{\star}(\theta_p) - E^{\star}_{\min}\right]$$

The first bracket is the *search shortfall* and the second the *selection gap*. A better search algorithm can only reduce the first term, which may even be negative. The second term remains after exhaustive search and depends on the protocol. $E^{\star}_{\min}$ uses test labels and serves only as a diagnostic.

# 4. Experimental setup

## 4.1 Data

The data are the hourly `time_series` package of Open Power System Data, release 2020-10-06 [@opsd2020; @wiese2019], which compiles ENTSO-E Transparency figures. We take load, solar generation and onshore wind generation for the four countries with the largest mean load that have all three series with under 1 % missing values: Germany (DE), France (FR), Great Britain (GB) and Spain (ES), from 1 January 2015 to 30 September 2020 (Table {tab:data}). Gaps in inputs are filled from the same hour of an earlier day; hours with a missing target are dropped from fitting and scoring.

Test years 2018 and 2019 form the primary evaluation. January to September 2020, which includes the pandemic demand shock, is a separate stress set.

## 4.2 Hypotheses and statistics

The hypotheses were written down before any model was trained. **H1:** the spread of test nRMSE across the four protocols (random search) exceeds the spread across the seven algorithms (protocol P2). **H2:** no algorithm has a lower test nRMSE than random search. **H3:** the gain of the guided algorithms over random search is smaller on test than on validation data. The primary setting is LightGBM, $B=50$, 2018 and 2019.

Hours and seeds are not independent pieces of evidence, so the unit of analysis is the series ($n=12$). Results are averaged over seeds and test years within a series. Paired two-sided Wilcoxon signed-rank tests [@wilcoxon1945; @demsar2006] are reported with Holm correction within each family, the rank-biserial correlation as effect size and bootstrap 95 % confidence intervals. Series from one country share weather and demand conditions, so the $p$-values should be read as descriptive of these series rather than of all power systems. The spread of a factor is the maximum minus the minimum of its mean test errors, as a percentage of the P2 random-search error. Because the optimiser spread is taken over seven levels and the protocol spread over four, H1 is tested in the harder direction.

{table:data}

## 4.3 Reference models and implementation

References are 24 h and 168 h persistence, ridge regression (penalty 1), LightGBM with default settings and a two-layer multilayer perceptron (64, 64 units) whose L2 penalty and number of epochs are chosen on the P2 year, averaged over five seeds. All are refitted on all data before each test year. Experiments ran on four CPU cores without a GPU, in Python with LightGBM 4.7, scikit-learn 1.10, Optuna 5.1 and SciPy 1.18.

## 4.4 Changes to the protocol

Three changes are reported openly. (i) Before any result, the restart rule of Section 3.4 was added because DE, GWO and WOA otherwise left part of the budget unused. (ii) The first full run showed ELM predictions of 23.8 GW for French solar generation. French solar data contain non-zero night values in summer 2018; an input that is almost constant in training then lay far outside its usual range and saturated the network. Inputs to the ELM, ridge and perceptron models are therefore clipped to ±5 training standard deviations, the perceptron is tuned, and those results were recomputed. LightGBM results did not change. (iii) The window-length ablation, the leave-one-series-out and per-type breakdowns, the ensemble comparison by protocol and the exhaustive-versus-random comparison and the robustness checks of Section 5.4 were added after the first results and are exploratory.
