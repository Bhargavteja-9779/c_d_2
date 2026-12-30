## 2.5 Month-block bagged ensemble selection

A search returns many configurations, and choosing only the best discards information about how uncertain that choice is. Ensemble selection adds models greedily, with replacement, to an averaged forecast [@caruana2004]. It can over-fit the validation set, which has been countered by bagging over model subsets [@caruana2004], over the validation data [@sun2011] or over validation points at each greedy step [@mustafa2020]; greedy selection on time-series validation windows is used in AutoML [@shchur2023]. We use a month-block variant of bagging [@breiman1996] that keeps the hours of a calendar month together [@carlstein1986]. From the 50 configurations of one random search and their validation-year forecasts: (1) draw 12 months with replacement; (2) run ten greedy selection steps on the mean squared error of the drawn months; (3) repeat 100 times and average the weight vectors; (4) apply the weights to the refitted models. It needs no further training. With only 12 blocks a resample can miss a whole season, which is a known weakness of the design.

The rule was chosen among several on the 12 original series (test years 2019 and 2020). Those series are therefore development data for it, and it was judged only on the eight further countries. Preferring configurations with steady monthly errors, also tried, did not help and was dropped.

## 2.6 Predicting the cost of a short window

Using only the validation year, the configuration that is best on a two-month block is compared, in every month outside the block, with the configuration that is best on the other eleven months. The average relative excess error over blocks and months is the *predicted penalty*. The *observed penalty* is the test-year excess of the two-month choice over the 12-month choice. We test whether the two are rank-correlated across series. Related work averages electricity price forecasts over several *training* windows [@hubicka2019; @marcjasz2018]; here the question concerns the *validation* window.

## 2.7 Reserve implied by the forecasts

For each country, net load is load minus solar and onshore wind generation. As a price-free measure of what forecast errors cost the system operator, we take the 95th percentile of net-load under-forecasts (upward reserve) plus the 95th percentile of over-forecasts (downward reserve), each over all hours, as a percentage of mean load. Percentiles of net-load forecast error are one input to reserve sizing [@holttinen2012]. This is an indicator for comparing tuning choices, not a reserve-sizing method.

## 2.8 Further inputs and a deep learner

**Weather.** Temperature, solar radiation, wind speed at 50 m and cloud amount at the target hour were averaged over five points per country from NASA POWER [@nasapower]. These are reanalysis values of the weather that occurred, not forecasts, so the accuracy obtained with them is an upper bound.

**Deep network.** A residual network [@he2016] maps the past 168 hours and the calendar of the target day to 24 hourly values, a direct multi-step design related to N-BEATS [@oreshkin2020] but much simpler. It is trained with Adam [@kingma2015]. The grid has 160 configurations: learning rate {3·10^-4^, 10^-3^, 3·10^-3^, 10^-2^}, width {64, 256}, residual blocks {1, 3}, dropout {0, 0.2} and epochs {5, 10, 20, 40, 80}, with one training seed. A budget of 50 covers 31 % of this grid, which limits what a comparison of search algorithms can show.

## 2.9 Confirmatory design

The hypotheses for these extensions were written and committed before any model saw the further countries, the weather inputs or the deep grid. The further countries are the next eight by mean load in which all three series have under 1 % missing values: Belgium, Czechia, Austria, Romania, Greece, Portugal, Bulgaria and Denmark (24 series, test years 2018 and 2019).
