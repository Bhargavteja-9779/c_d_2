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

Short-term forecasts of electricity demand, solar and wind generation support unit commitment, reserve sizing and market bidding \[1, 2\]. Forecasting models have hyperparameters, and tuning them with metaheuristics is common \[3\]. A tuning run has two parts: a *search algorithm* that proposes configurations and a *validation protocol* that scores them on held-out data. Comparisons usually vary the first, although for time series the hold-out design is known to affect performance estimates \[4, 5, 6\]. We ask which of the two matters more for out-of-sample error.

The closest study compared seven optimisers for one-hour-ahead solar irradiance forecasting with deep networks at one site \[7\]; differences were small or absent, depending on the fidelity of the objective. Here (i) the validation protocol is an experimental factor compared directly with the algorithm, (ii) every configuration is evaluated, so searches are replayed against complete error tables in the manner of tabular benchmarks \[8\] and the best possible choice is known, and (iii) day-ahead load, solar and wind are covered for four countries. Random search is a strong baseline \[9\], several metaphor-based optimisers have been criticised for weak novelty \[10, 11\], and selecting on finite validation data can over-fit \[12, 13, 14\]. No new optimiser is proposed; the contribution is controlled evidence on where tuning effort pays off.

# 2. Data and method

## 2.1 Data and task

We use hourly load, solar and onshore wind generation from Open Power System Data, release 2020-10-06 \[15, 16\], for Germany (DE), France (FR), Great Britain (GB) and Spain (ES), January 2015 to September 2020: the four largest-load countries having all three series with under 1 % missing values. All 24 hours of day $D$ are forecast at the end of day $D-1$ from 16 inputs: lagged values (24 to 336 h), statistics of earlier days and calendar terms. No weather forecasts are used, and no input uses day $D$ or later (verified by an automated test). Test years 2018 and 2019 are primary; January to September 2020 is a stress set.

## 2.2 Validation protocols

For test year $Y$ and $v=Y-1$, all protocols use only data before $Y$ (Figure 1): **P1** validates on November and December of $v$; **P2** on the whole of year $v$; **P3** on four quarterly rolling origins in $v$; **P4** on a random 20 % of earlier days, which leaks temporal context. The chosen configuration is refitted on all data before $Y$ and scored once on $Y$. The score is the root-mean-square error divided by the series mean before $Y$ (nRMSE).

![Figure 1. Data used for fitting and validation by each protocol (test year 2019). P4 is drawn schematically.](figures/fig2_protocols.png){width=4.9in}

## 2.3 Learners and search algorithms

**LightGBM** \[17\]: learning rate {0.02, 0.05, 0.1, 0.2}, leaves {7, 15, 31, 63}, minimum leaf samples {5, 20, 80, 320}, feature fraction {0.6, 1}, rounds {25, 50, 100, 200, 400} (640 configurations). **Extreme learning machine (ELM)** \[18\]: hidden units {50, 100, 200, 400, 800}, eight input scales from 0.03 to 3 and nine ridge penalties from $10^{-6}$ to $10^2$ (360 configurations).

Every configuration is trained under every protocol. Seven algorithms are then replayed on the tables: random search, TPE \[19, 20\], PSO \[21\], GA \[22\], DE \[23\], GWO \[24\] and WOA \[25\], with standard control parameters, 50 seeds and budgets of 20, 50 and 100 *distinct* configurations. Population methods (10 individuals, positions rounded to the grid) are restarted with memory kept when they stall, so all use the full budget. The *selection gap* is the excess test error of the best configuration on validation over the best configuration on test data; no search algorithm can remove it.

## 2.4 Hypotheses and statistics

Written before any model was trained: **H1** the spread (maximum minus minimum) of test error across protocols (random search) exceeds that across algorithms (protocol P2); **H2** no algorithm beats random search; **H3** gains over random search are smaller on test than on validation data. The primary setting is LightGBM with 50 evaluations. The unit of analysis is the series ($n=12$), averaged over seeds and years. We use two-sided Wilcoxon signed-rank tests \[26, 27\] with Holm correction and bootstrap 95 % confidence intervals.

**Departures from the protocol.** The restart rule was added before any result, after a dry run. The first full run showed an ELM failure: non-zero night values in French solar data made a near-constant input extreme. Standardised inputs are now clipped to ±5 for the ELM and the reference models, the perceptron (MLP) is tuned, and those results were recomputed; LightGBM was unaffected. The window-length test and robustness checks were added after the first results and are exploratory.

# 3. Results

## 3.1 Accuracy

For load, tuned LightGBM has the lowest error (4.36 % against 4.38 % for the MLP and 5.75 % for ridge regression with penalty 1). Without weather inputs, simpler models match or beat it for solar and wind (Table 1), so those series show how tuning behaves rather than which forecaster is best.

::: {custom-style="Table Caption"}
**Table 1.** Test nRMSE (%), mean of 2018 and 2019 over four countries. Tuned models: random search, 50 evaluations.
:::

| Model | Load | Solar | Wind |
|--------------------|-----|-----|------|
| Persistence (168 h) | 8.55 | 76.35 | 107.37 |
| Ridge regression | 5.75 | 50.08 | 63.29 |
| MLP, tuned | 4.38 | 50.32 | 63.66 |
| LightGBM, default | 4.47 | 53.50 | 65.93 |
| ELM, tuned (P2) | 4.45 | 50.74 | 63.21 |
| LightGBM, tuned (P2) | 4.36 | 51.51 | 64.65 |


## 3.2 Search algorithms

All guided algorithms reached lower validation error than random search. For LightGBM their mean test advantage was 0.12-0.44 %, none significant after Holm correction (Table 2); the same held for the ELM. This is not equivalence: several unadjusted intervals exclude zero, and at 20 evaluations TPE did beat random search (-0.55 %, adjusted p = 0.015). The mean validation gain of 0.42 % fell to 0.22 % on test data (p = 0.016), supporting H3, although this shrinkage was not significant at 20 or 100 evaluations or in 2020.

::: {custom-style="Table Caption"}
**Table 2.** LightGBM: search algorithms against random search (protocol P2, 50 evaluations). Negative differences favour the algorithm.
:::

| Optimiser | Test difference (%) [95 % CI] | Holm p | Gain on validation (%) | Gain on test (%) |
|---------|--------------------|------|--------------|--------------|
| TPE | -0.44 [-0.85, -0.10] | 0.313 | 0.67 | 0.44 |
| PSO | -0.28 [-0.61, -0.03] | 0.439 | 0.54 | 0.28 |
| GA | -0.17 [-0.34, -0.01] | 0.454 | 0.38 | 0.17 |
| DE | -0.12 [-0.29, +0.03] | 0.467 | 0.32 | 0.12 |
| GWO | -0.19 [-0.43, +0.01] | 0.467 | 0.35 | 0.19 |
| WOA | -0.15 [-0.30, -0.03] | 0.386 | 0.28 | 0.15 |


## 3.3 Validation protocols

For LightGBM, test error varied by 1.67 % across protocols and 0.57 % across algorithms; the protocol spread was larger for 11 of 12 series (Figure 2; p = 0.003, rank-biserial r = 0.90), supporting H1. Table 3 shows that the two-month hold-out drives this: P1 was worse than P2 on every series. Without P1 the protocol spread is 0.54 %, no larger than the algorithm spread, and between P2 and P3 it is 0.20 % although P3 needs four times as many fits. The selection gap was 1.46 % for P2 and 3.55 % for P1.

![Figure 2. Spread of test nRMSE across validation protocols and across search algorithms for each series. One ELM bar is cut at 10 %; its value is printed.](figures/fig3_spread.png){width=5.2in}

::: {custom-style="Table Caption"}
**Table 3.** Validation protocols against the full-year hold-out (random search, 50 evaluations). Positive values are worse.
:::

| Protocol | LightGBM: difference (%) [95 % CI] | LightGBM: Holm p | ELM: difference (%) [95 % CI] | ELM: Holm p |
|--------------------|--------------------|--------------|--------------------|-----------|
| P1 recent (2 months) | +1.53 [+0.98, +2.20] | 0.001 | +3.41 [+0.14, +9.40] | 0.103 |
| P3 rolling origin | +0.00 [-0.15, +0.20] | 0.233 | -0.03 [-0.11, +0.09] | 0.259 |
| P4 shuffled days | +0.38 [+0.18, +0.62] | 0.007 | +0.26 [-0.17, +0.72] | 0.380 |


**Length or season?** Because P1 is both short and in winter, the full-year models were re-scored on shorter windows of the same year with training data unchanged (Figure 3). In 2019 the LightGBM penalty against 12 months was 2.43 % for two months, 1.77 % for three and 0.75 % for six, and LightGBM paid a penalty at all six positions of the two-month window (the ELM did not at every position). For LightGBM, length rather than the particular season is the main cause.

![Figure 3. Test-error penalty of short validation windows with the training data held fixed (test year 2019).](figures/fig9_windows.png){width=5.3in}

## 3.4 Robustness and limits of the finding

For LightGBM the ordering held at every budget, in each test year, in 2020 (Table 4), in all four countries and with any one series left out. The protocol spread was 1.47-1.89 % under each algorithm and the algorithm spread 0.45-0.79 % under each protocol.

The ELM does **not** replicate H1. Its spreads were 3.84 % (protocols) and 1.57 % (algorithms), p = 0.470, with the mean driven by French solar. The algorithm mattered more for load (2.36 % against 0.51 %) and the protocol more for solar and wind.

::: {custom-style="Table Caption"}
**Table 4.** Mean spread of test nRMSE across protocols and across algorithms.
:::

| Setting | Protocols (%) | Algorithms (%) | Series with protocols larger | p |
|-------------------------|-------------|--------------|--------------|-----|
| LightGBM, primary | 1.67 | 0.57 | 11/12 | 0.003 |
| LightGBM, 20 evaluations | 1.26 | 0.65 | 10/12 | 0.027 |
| LightGBM, 100 evaluations | 1.76 | 0.52 | 10/12 | 0.002 |
| LightGBM, 2020 | 2.36 | 0.80 | 10/12 | 0.009 |
| ELM, 2018-2019 | 3.84 | 1.57 | 9/12 | 0.470 |
| ELM, 2020 | 6.09 | 4.20 | 9/12 | 0.176 |


The random seed of the search explained 69 % of the within-series variance of LightGBM test error, the protocol 28 % and the algorithm 1.6 %, so single-run comparisons of optimisers are unreliable. Averaging the ten best random-search configurations, a known ensemble method \[28\], lowered LightGBM error on all 12 series (mean 0.71 %, p < 0.001), more than any change of algorithm. The full LightGBM grid takes about 98 s per split on one CPU thread.

# 4. Discussion and limitations

For gradient-boosted trees these data suggest: validate on a window that covers a year; average the best few configurations; only then consider the search algorithm. That a two-month window selects less reliably than a year is expected in direction; what is measured here is its size relative to the choice of optimiser. The small optimiser effect and the large seed effect agree with \[7\], and the loss of validation gains on later data is consistent with over-tuning \[13\]. A claimed optimiser improvement of a fraction of a percent from one split and one seed lies within the variation seen here.

**Limitations.** No weather forecasts are used, and results could differ with them. Only two learners and grids of at most five dimensions were studied; guided search may gain more in large or continuous spaces. Control parameters of the metaheuristics were not tuned. The 12 series come from four European countries and are not independent. Inputs assume that all of day $D-1$ is available, which is optimistic. The data contain reporting artefacts, including a 158 GW French load reading in 2020; the 2020 result holds without that series.

# 5. Conclusion

Across twelve energy series, the validation window mattered more than the search algorithm for gradient-boosted trees, mainly because a two-month hold-out chose worse configurations. Among year-long temporal protocols and among seven algorithms the differences were small. The extreme learning machine showed no such ordering. Future work should use archived weather forecasts, deep forecasters and continuous search spaces.

# Declarations {-}

**Consent for publication.** Not applicable. **Availability of data and materials.** Data: Open Power System Data \[15\]. Code and results: from the corresponding author. [Add repository link.] **Funding.** [State source or "None".] **Conflict of interest.** The authors declare none. [Confirm.]

**Use of AI tools.** An AI assistant (Claude Code, Anthropic) was used to design and implement the experiments, run the analysis and draft the manuscript. [Authors: adapt to the publisher's policy and confirm you have checked the work and take responsibility for it.]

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
\[7\] S. A. Pérez-Rodríguez *et al.*, "Comparative benchmark of metaheuristic and model-based hyperparameter optimization for deep learning models in global solar irradiance forecasting," *Algorithms*, vol. 19, no. 11, art. 929, 2026. doi: 10.3390/a19110929.
:::

::: {custom-style="Bibliography"}
\[8\] A. Klein and F. Hutter, "Tabular benchmarks for joint architecture and hyperparameter optimization," arXiv:1905.04970, 2019.
:::

::: {custom-style="Bibliography"}
\[9\] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *J. Mach. Learn. Res.*, vol. 13, pp. 281-305, 2012.
:::

::: {custom-style="Bibliography"}
\[10\] K. Sörensen, "Metaheuristics: The metaphor exposed," *Int. Trans. Oper. Res.*, vol. 22, no. 1, pp. 3-18, 2015. doi: 10.1111/itor.12001.
:::

::: {custom-style="Bibliography"}
\[11\] C. L. Camacho-Villalón, M. Dorigo, and T. Stützle, "Exposing the grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms: Six misleading optimization techniques inspired by bestial metaphors," *Int. Trans. Oper. Res.*, vol. 30, no. 6, pp. 2945-2971, 2023. doi: 10.1111/itor.13176.
:::

::: {custom-style="Bibliography"}
\[12\] G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," *J. Mach. Learn. Res.*, vol. 11, pp. 2079-2107, 2010.
:::

::: {custom-style="Bibliography"}
\[13\] L. Schneider, B. Bischl, and M. Feurer, "Overtuning in hyperparameter optimization," in *Proc. 4th Int. Conf. Automated Machine Learning (AutoML)*, 2025. arXiv:2506.19540.
:::

::: {custom-style="Bibliography"}
\[14\] T. Nagler, L. Schneider, B. Bischl, and M. Feurer, "Reshuffling resampling splits can improve generalization of hyperparameter optimization," in *Advances in Neural Information Processing Systems 37*, 2024. arXiv:2405.15393.
:::

::: {custom-style="Bibliography"}
\[15\] Open Power System Data, "Data package time series, version 2020-10-06," 2020. [Online]. Available: https://data.open-power-system-data.org/time_series/2020-10-06/.
:::

::: {custom-style="Bibliography"}
\[16\] F. Wiese *et al.*, "Open Power System Data: Frictionless data for electricity system modelling," *Appl. Energy*, vol. 236, pp. 401-409, 2019. doi: 10.1016/j.apenergy.2018.11.097.
:::

::: {custom-style="Bibliography"}
\[17\] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30*, 2017.
:::

::: {custom-style="Bibliography"}
\[18\] G.-B. Huang, Q.-Y. Zhu, and C.-K. Siew, "Extreme learning machine: Theory and applications," *Neurocomputing*, vol. 70, no. 1-3, pp. 489-501, 2006. doi: 10.1016/j.neucom.2005.12.126.
:::

::: {custom-style="Bibliography"}
\[19\] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in *Advances in Neural Information Processing Systems 24*, 2011.
:::

::: {custom-style="Bibliography"}
\[20\] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2019, pp. 2623-2631. doi: 10.1145/3292500.3330701.
:::

::: {custom-style="Bibliography"}
\[21\] J. Kennedy and R. Eberhart, "Particle swarm optimization," in *Proc. Int. Conf. Neural Networks (ICNN)*, 1995, vol. 4, pp. 1942-1948. doi: 10.1109/ICNN.1995.488968.
:::

::: {custom-style="Bibliography"}
\[22\] J. H. Holland, *Adaptation in Natural and Artificial Systems*. Cambridge, MA: MIT Press, 1992. doi: 10.7551/mitpress/1090.001.0001.
:::

::: {custom-style="Bibliography"}
\[23\] R. Storn and K. Price, "Differential evolution: A simple and efficient heuristic for global optimization over continuous spaces," *J. Glob. Optim.*, vol. 11, no. 4, pp. 341-359, 1997. doi: 10.1023/A:1008202821328.
:::

::: {custom-style="Bibliography"}
\[24\] S. Mirjalili, S. M. Mirjalili, and A. Lewis, "Grey wolf optimizer," *Adv. Eng. Softw.*, vol. 69, pp. 46-61, 2014. doi: 10.1016/j.advengsoft.2013.12.007.
:::

::: {custom-style="Bibliography"}
\[25\] S. Mirjalili and A. Lewis, "The whale optimization algorithm," *Adv. Eng. Softw.*, vol. 95, pp. 51-67, 2016. doi: 10.1016/j.advengsoft.2016.01.008.
:::

::: {custom-style="Bibliography"}
\[26\] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80-83, 1945. doi: 10.2307/3001968.
:::

::: {custom-style="Bibliography"}
\[27\] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Mach. Learn. Res.*, vol. 7, pp. 1-30, 2006.
:::

::: {custom-style="Bibliography"}
\[28\] R. Caruana, A. Niculescu-Mizil, G. Crew, and A. Ksikes, "Ensemble selection from libraries of models," in *Proc. 21st Int. Conf. Machine Learning (ICML)*, 2004. doi: 10.1145/1015330.1015432.
:::
