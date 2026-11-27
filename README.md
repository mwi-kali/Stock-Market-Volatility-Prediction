# Stock Market Volatility Prediction

The notebooks forecast how much the S&P 500 and three large stocks will move over the next week, score every forecast in the same walk forward over 549 weeks from 2015 to mid 2025, and test whether GARCH models old and new, machine learning, pretrained time series models with and without a calendar of known events, macro data or news uncertainty beat HAR-RV, the standard benchmark for realised volatility. The project ends with a ranking of every model tried and a recommendation for each kind of series.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

## The question

Before a position is sized, a stop is set or an option is priced, someone has to say how far an index or a stock is likely to move over the next five trading days. The project asks three questions about that number. How large is next week's variance likely to be? Can it be forecast better than the usual volatility models manage, with HAR-RV as the benchmark? Do news or macro data add anything once the obvious volatility signals are in?

Every forecast is made at the close of a week's last trading day and covers the next five trading days. The target is the realised variance of that week, the sum of the five squared daily log returns. A model only sees data up to its forecast origin, and a regression only trains on rows whose target was complete by then. Forecasts are compared with QLIKE, the loss that treats an error in relative terms, with the squared error beside it, and with the Diebold and Mariano test.

## The data

`data/daily_returns.csv` holds the daily log return and the Garman and Klass range variance of the S&P 500 index, NVIDIA, JPMorgan Chase and Exxon Mobil for 5,163 trading days from January 2005 to 11 July 2025, computed from Yahoo Finance prices. Yahoo's terms do not allow the prices themselves to be redistributed, so only these derived series are committed, and DATA_SOURCES.md gives a one line fetch for the prices. `data/macro_daily.csv` holds public domain FRED series for the 10 year and 3 month Treasury rates, the broad dollar index and WTI oil, and the daily news based Economic Policy Uncertainty index of Baker, Bloom and Davis. `data/events.csv` lists 164 scheduled FOMC meetings from the Federal Reserve Board and 246 quarterly results releases from SEC EDGAR. [DATA_SOURCES.md](DATA_SOURCES.md) gives the sources, the terms, the meaning of each column, the series left out for licence reasons and what the data cannot show.

## Results

The story runs in the order of the notebooks.

### What the data show

Monthly volatility of the S&P 500 runs from 3.8% to 93.0% a year over the sample. The size of a move keeps its memory for months while its direction has almost none, falls predict more variance than rises, NVIDIA's earnings days carry 8.54 times the variance of other days, and the weekly realised variance from daily data is noisy.

### The standard models

On the 549 weekly origins from January 2015 to July 2025, HAR-RV is hard to beat. Only four of 56 Diebold and Mariano tests favour a standard model over it at the 5% level, and two of those belong to range HAR-RV, which feeds the less noisy range variance into the same regression. The squared error gives 0.666 to 0.768 of its weight to the worst 1% of weeks for the S&P 500 and JPMorgan Chase, which is why QLIKE is the main loss.

### Machine learning

Ridge regression on 18 features known at the close has the lowest QLIKE of every model for NVIDIA, JPMorgan Chase and Exxon Mobil. For the S&P 500 only TabPFN is lower, 0.404 against 0.412, and TabPFN does not differ significantly from a ridge fitted on the same rows. The features are the HAR terms, the range variance, terms for falls, the technical indicators of the original project and flags for an earnings release or an FOMC meeting in the coming week. The earnings flag does most of the work for NVIDIA, the range variance and the downside terms for the others, and the technical indicators add nothing. Gradient boosting loses to ridge everywhere.

| Model | S&P 500 | NVIDIA | JPMorgan Chase | Exxon Mobil |
|---|---|---|---|---|
| Last week's variance | 1.019 | 1.355 | 1.313 | 0.950 |
| EWMA, RiskMetrics 0.94 | 0.535 | 0.665 | 0.587 | 0.408 |
| GJR-GARCH with t errors | 0.443 | 0.611 | 0.505 | 0.389 |
| HAR-RV | 0.456 | 0.554 | 0.566 | 0.409 |
| Range HAR-RV | 0.445 | 0.570 | 0.495 | 0.391 |
| Ridge on 18 features | 0.412 | 0.455 | 0.480 | 0.363 |
| Gradient boosting on 18 features | 0.478 | 0.467 | 0.536 | 0.420 |
| TabPFN v2, 520 weekly rows | 0.404 | 0.486 | 0.483 | 0.388 |
| Chronos-Bolt small, zero shot | 0.484 | 0.579 | 0.554 | 0.413 |
| TimesFM 2.0, zero shot | 0.516 | 0.576 | 0.578 | 0.422 |

The table gives the mean QLIKE over the 549 weeks, and lower is better. Ridge beats HAR-RV at the 5% level for NVIDIA, JPMorgan Chase and Exxon Mobil (DM minus 2.68, minus 3.34 and minus 2.74, against minus 1.62 for the S&P 500) and beats range HAR-RV for the S&P 500 and NVIDIA. Its squared error is worse than HAR-RV's for the S&P 500 (341.7 against 195.5) and Exxon Mobil, because a log model overshoots in a few extreme weeks. TabPFN trains on fewer rows and is refitted less often than the main ridge, so it is compared with a ridge on the same rows, which it matches with no significant difference for any series.

### Pretrained models

Chronos-Bolt small, which has never seen these series, is statistically level with HAR-RV for all four once it is handed the weekly variance in logs and its median is converted to a mean, and its 10% to 90% band holds 0.760 to 0.780 of the weeks. TimesFM 2.0, about ten times larger, is no better. It is significantly worse than HAR-RV for the S&P 500 and than ridge for three series, and its forecasts correlate with Chronos-Bolt's at 0.956 to 0.973. Ridge ranks first for every series among ten single and averaged models.

### Macro and news

None of the lagged macro or news signals correlates with what range HAR-RV misses by as much as 0.1. Adding news uncertainty, rates or dollar and oil volatility never improves range HAR-RV significantly, adding all the signals at once makes every series worse, and gradient boosting with the signals is worse than without. Headline sentiment was dropped because no redistributable archive of dated headlines was found.

### Using the forecast

Holding the S&P 500 at a weight of 15% over the forecast volatility, capped at 1.5 and rebalanced weekly, cut the worst drawdown from 34.15% for buying and holding to 24.75% with HAR-RV and 26.28% with ridge, while a constant weight with the same average exposure lost 36.77%.

| Strategy, January 2015 to July 2025 | Annual return | Annual volatility | Worst drawdown | Return over volatility |
|---|---|---|---|---|
| Buy and hold | 11.37% | 17.12% | 34.15% | 0.66 |
| Constant weight of 1.09 | 12.29% | 18.67% | 36.77% | 0.66 |
| Target 15% with last week's variance | 11.12% | 16.44% | 28.24% | 0.68 |
| Target 15% with HAR-RV | 10.24% | 14.48% | 24.75% | 0.71 |
| Target 15% with ridge | 8.61% | 14.54% | 26.28% | 0.59 |

The forecast with the best QLIKE did not give the best strategy. Ridge reads calm weeks as very calm and keeps the weight above 1 in 328 of 549 weeks, and the plain HAR-RV rule had the best ratio of return to volatility. Trading costs, dividends and interest on cash are left out.

### Pretrained models that read the calendar

Chronos-2, released in October 2025, accepts covariates whose future values are known. Given the earnings and FOMC dates of the coming week and the range variance as a past covariate, it improves on its own score for every series and is ahead of Chronos-Bolt for all four, level with HAR-RV and still behind ridge, with 95% block bootstrap intervals for the QLIKE gap that exclude zero for the S&P 500, NVIDIA and JPMorgan Chase. The calendar cuts its underprediction of NVIDIA's earnings weeks from a factor of 4.201 to 3.307, and forecasting the four series jointly gave no significant gain.

TimesFM 2.5, whose package reached PyPI in June 2026, reads the same calendar through XReg, an in context linear regression on known future values. It goes further. On all 549 weeks it has the lowest NVIDIA score of any model in the project and underpredicts NVIDIA's earnings weeks by a factor of only 1.483, closer to 1 than ridge's 1.730. For NVIDIA it beats HAR-RV with an interval that excludes zero and cannot be told apart from ridge, while for the S&P 500 and JPMorgan Chase ridge still beats it significantly. Its 10% to 90% band holds 0.772 to 0.809 of the weeks. Without the calendar TimesFM 2.5 is the worst NVIDIA model on the weeks where both versions run.

| Model, 549 weeks | S&P 500 | NVIDIA | JPMorgan Chase | Exxon Mobil |
|---|---|---|---|---|
| HAR-RV | 0.456 | 0.554 | 0.566 | 0.409 |
| Ridge on 18 features | 0.412 | 0.455 | 0.480 | 0.363 |
| Chronos-2 with calendar and range covariates | 0.467 | 0.525 | 0.537 | 0.405 |
| TimesFM 2.5 with the calendar through XReg | 0.471 | 0.445 | 0.528 | 0.408 |

### The classical side, revisited

`statsforecast` 2.1 replaces Numba with compiled C++ and adds t errors to its state space models and a `conformal_error` method for intervals. Its GARCH(1,1) fits as fast as `arch`, but refitted every week its optimiser lands on a corner with almost no persistence in 0.226 of the S&P 500 fits and 0.259 of Exxon Mobil's, which makes it the worst model for those two series (QLIKE 0.628 and 0.537). Exponential smoothing of the weekly log variance is behind HAR-RV for every series, and the conformal intervals cover 0.749 to 0.761 of the weeks against 0.783 to 0.803 for the native ones.

`arch` 9, released in November 2026, adds FIAPARCH, a long memory asymmetric GARCH, NGARCH, `append` for updating a fitted model with new data, and backtests of value at risk. FIAPARCH is the surprise of the last round. It scores 0.402 for the S&P 500 and 0.479 for JPMorgan Chase, beats HAR-RV and GJR-GARCH significantly for both and is level with ridge there, while NGARCH stays within 0.012 of GJR-GARCH. HAR-X, the HAR regression with the earnings and FOMC days as inputs, matches ridge and TimesFM 2.5 for NVIDIA (0.455). The new backtests accept the weekly 95% value at risk of every GARCH model, and reject the 99% value at risk from a normal quantile for three of the four series, with 12 to 19 exceptions where 5.5 are expected.

### Where the project ends up

Every model below is scored on the same 549 weeks. The table shows the eleven best of the twenty models in the final ranking, by mean QLIKE over the four series, and the last one.

| Rank | Model | S&P 500 | NVIDIA | JPMorgan Chase | Exxon Mobil | Mean |
|---|---|---|---|---|---|---|
| 1 | Ridge on 18 features | 0.412 | 0.455 | 0.480 | 0.363 | 0.428 |
| 2 | TabPFN v2 | 0.404 | 0.486 | 0.483 | 0.388 | 0.440 |
| 3 | FIAPARCH (arch 9) | 0.402 | 0.580 | 0.479 | 0.386 | 0.461 |
| 4 | TimesFM 2.5 with the calendar | 0.471 | 0.445 | 0.528 | 0.408 | 0.463 |
| 5 | Gradient boosting | 0.478 | 0.467 | 0.536 | 0.420 | 0.475 |
| 6 | Range HAR-RV | 0.445 | 0.570 | 0.495 | 0.391 | 0.476 |
| 7 | HAR-X with the calendar | 0.462 | 0.455 | 0.570 | 0.419 | 0.476 |
| 8 | Chronos-2 with calendar and range | 0.467 | 0.525 | 0.537 | 0.405 | 0.484 |
| 9 | NGARCH (arch 9) | 0.437 | 0.623 | 0.502 | 0.384 | 0.486 |
| 10 | GJR-GARCH | 0.443 | 0.611 | 0.505 | 0.389 | 0.487 |
| 11 | HAR-RV, the benchmark | 0.456 | 0.554 | 0.566 | 0.409 | 0.496 |
| 20 | Last week's variance | 1.019 | 1.355 | 1.313 | 0.950 | 1.159 |

FIAPARCH is best for the S&P 500 and JPMorgan Chase and TimesFM 2.5 with the calendar for NVIDIA, each within the noise of ridge, and ridge is best for Exxon Mobil, ahead of FIAPARCH by a significant margin. Ridge wins on average because it is never far from the best. Three findings run through the whole project. The size of a move is predictable and its direction is not. For a stock whose largest weeks are dated results, knowing the dates matters more than the choice of model. And no macro series, news index or pretrained model without the calendar beat a regression on the series' own history.

## Keeping the environment current

The project was built in 2025 on packages published by 18 July 2025 and moved its pins forward four times in 2026. Each move reran every notebook on the new versions with the data unchanged, so any change in a result comes from the packages.

| Pins published by | uv | Python | What changed |
|---|---|---|---|
| 18 July 2025 | 0.7.21 | 3.13.5 | the original environment |
| 20 January 2026 | 0.9.26 | 3.13.11 | TabPFN moved to a newer package with the same weights, a change in its third decimal |
| 20 June 2026 | 0.11.23 | 3.13.14 | scikit-learn 1.9 changed gradient boosting, for example Exxon Mobil from 0.414 to 0.420, and TabPFN moved again |
| 25 July 2026 | 0.11.32 | 3.13.14 | statsforecast 2.1 required pandas below 3.0, and no result changed. Python 3.13.15 came out only in August |
| 15 November 2026 | 0.13.8 | 3.13.18 | TabPFN moved once more, to 0.486 for NVIDIA and 0.388 for Exxon Mobil, and the earnings week ratios of TimesFM 2.5 with the calendar moved in the third decimal, for example 1.478 to 1.483 for NVIDIA |

transformers is held below 5.20 in the last environment, because from 5.20 on every import of a model prints a notice from PyTorch's distributed launcher on macOS, a feature the notebooks do not use.

## The notebooks

Read the notebooks in this order. Each one reads its data from `data/` and rebuilds every model it needs with seed 42, so any notebook also runs on its own. The run times come from the committed run on a laptop CPU, about 17 minutes for the whole set, and move with the load on the machine.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Stock_Market_Volatility_Prediction_Exploratory_Data_Analysis_%28EDA%29.ipynb) | How large and fat tailed are the moves, how long does volatility remember, do falls predict more than rises, what do earnings and FOMC days do, and how noisy is a week's variance from daily data? | under half a minute |
| [Walk Forward Evaluation and Baselines](notebooks/Stock_Market_Volatility_Prediction_Walk_Forward_Evaluation_and_Baselines.ipynb) | Which loss to trust with a noisy target, how far EWMA, GARCH, GJR-GARCH and HAR-RV get, and does any of them beat HAR-RV under the Diebold and Mariano test? | about 10 seconds |
| [Machine Learning on Technical Features](notebooks/Stock_Market_Volatility_Prediction_Machine_Learning_on_Technical_Features.ipynb) | Do ridge and gradient boosting beat HAR-RV, which feature groups do the work, which features stay important across regimes, how do errors behave around earnings and FOMC weeks, and does TabPFN beat ridge? | 2 to 4 minutes, most of it the TabPFN fits |
| [Zero Shot Forecasts from Chronos-Bolt](notebooks/Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_Chronos_Bolt.ipynb) | Which input suits a pretrained model, median or mean, how much history does it need, does it beat HAR-RV with no fitting, and can its quantiles be trusted? | 1.5 to 2 minutes |
| [Macro and News Signals](notebooks/Stock_Market_Volatility_Prediction_Macro_and_News_Signals.ipynb) | Do news uncertainty, rates, the dollar or oil add anything to range HAR-RV, in turbulent weeks or through a flexible model, and does the publication lag matter? | under a minute |
| [Zero Shot Forecasts from TimesFM 2.0](notebooks/Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_TimesFM_2.ipynb) | Does a larger pretrained model beat Chronos-Bolt, HAR-RV and ridge, do the pretrained models agree, do averages help, and what does each forecast cost? | 1 to 2 minutes after the first download |
| [Scoring the Example Weeks](notebooks/Stock_Market_Volatility_Prediction_Scoring_the_Example_Weeks.ipynb) | What did ridge forecast for six named weeks from the calm of 2017 to the tariff shock of 2025, what drove each forecast, and does sizing a position by the forecast cut drawdowns? | about 5 seconds |
| [Chronos-2 with Calendar Covariates](notebooks/Stock_Market_Volatility_Prediction_Chronos_2_with_Calendar_Covariates.ipynb) | Does Chronos-2 with the earnings and FOMC calendar as known future covariates and the range variance as a past covariate beat Chronos-Bolt, HAR-RV and ridge, does forecasting the series jointly help, and does anything change for the decision? | 6 to 10 minutes, most of it the covariate runs |
| [Zero Shot Forecasts from TimesFM 2.5](notebooks/Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_TimesFM_2_5.ipynb) | Does TimesFM 2.5 with the earnings and FOMC calendar through XReg beat HAR-RV and ridge on all 549 weeks and Chronos-2 on every fourth week, does the calendar fix the earnings weeks, and are its bands calibrated? | 2 to 4 minutes |
| [Statsforecast 2.1 Baselines](notebooks/Stock_Market_Volatility_Prediction_Statsforecast_2_1_Baselines.ipynb) | Is the C++ GARCH of statsforecast 2.1 a faster or better GARCH than arch, do t errors help exponential smoothing of the weekly variance, and are the new conformal intervals calibrated? | 1 to 2 minutes |
| [GARCH Family with arch 9](notebooks/Stock_Market_Volatility_Prediction_GARCH_Family_with_arch_9.ipynb) | Do FIAPARCH, NGARCH and HAR-X with the calendar beat HAR-RV, ridge and TimesFM 2.5, does the forecast give a sound value at risk, and where does every model tried since 2025 rank? | 1 to 2 minutes |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

The first run downloads the pretrained weights from Hugging Face into the local cache, about 225 MB for the two Chronos-Bolt sizes, 480 MB for Chronos-2, 2 GB for TimesFM 2.0, 925 MB for TimesFM 2.5 and 44 MB for TabPFN, each pinned to a revision. TabPFN runs with its usage reporting turned off. Later runs read the weights from the cache. `uv run jupyter lab` opens the notebooks when jupyterlab is installed in `.venv`. The project does not list jupyterlab as a dependency, so on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target.

## Project structure

```text
Stock-Market-Volatility-Prediction/
├── data/
│   ├── daily_returns.csv       daily log returns and range variance, four series, 20,652 rows
│   ├── events.csv              FOMC meetings and quarterly results releases, 410 rows
│   └── macro_daily.csv         Treasury rates, dollar, oil and news uncertainty from FRED, 5,421 rows
├── notebooks/
│   ├── Stock_Market_Volatility_Prediction_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Stock_Market_Volatility_Prediction_Walk_Forward_Evaluation_and_Baselines.ipynb
│   ├── Stock_Market_Volatility_Prediction_Machine_Learning_on_Technical_Features.ipynb
│   ├── Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_Chronos_Bolt.ipynb
│   ├── Stock_Market_Volatility_Prediction_Macro_and_News_Signals.ipynb
│   ├── Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_TimesFM_2.ipynb
│   ├── Stock_Market_Volatility_Prediction_Scoring_the_Example_Weeks.ipynb
│   ├── Stock_Market_Volatility_Prediction_Chronos_2_with_Calendar_Covariates.ipynb
│   ├── Stock_Market_Volatility_Prediction_Zero_Shot_Forecasts_from_TimesFM_2_5.ipynb
│   ├── Stock_Market_Volatility_Prediction_Statsforecast_2_1_Baselines.ipynb
│   └── Stock_Market_Volatility_Prediction_GARCH_Family_with_arch_9.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 and 3.13 |
| Environment | uv with `uv.lock`, `package = false`, dependencies as published by 15 November 2026 |
| Data | pandas, NumPy, SciPy |
| Volatility models | arch (GARCH, GJR-GARCH, NGARCH, FIAPARCH, HAR-X and value at risk backtests), statsforecast (GARCH and ETS), least squares HAR-RV in NumPy |
| Machine learning | scikit-learn (ridge, histogram gradient boosting, permutation importance), threadpoolctl, TabPFN |
| Pretrained time series models | chronos-forecasting (Chronos-Bolt and Chronos-2), Hugging Face transformers (TimesFM 2.0), timesfm (TimesFM 2.5, with XReg on the CPU build of JAX), PyTorch on the CPU |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## What to do with this

The forecasts help size risk for the coming week. For an index or a stock without dominant scheduled events, use ridge on the volatility history, the range variance and the downside terms, or FIAPARCH from `arch` 9 when a model without features is wanted. For a single stock whose largest weeks are earnings releases, give the model the calendar, through ridge, HAR-X with the calendar or TimesFM 2.5 with XReg, which do about equally well and the last of which also gives a calibrated band without fitting. For sizing a position against a volatility target, HAR-RV gave the best ratio of return to volatility and cut the worst drawdown of the S&P 500 by about a quarter. For weekly GARCH refits use `arch`, since the `statsforecast` 2.1 GARCH fell into degenerate fits on these series. For a 99% value at risk none of the variance forecasts is enough on its own.

The limits are worth keeping in mind. Four series cover one index and three very large American companies over ten and a half years of forecasts, so nothing here speaks for small companies, other markets or other horizons. The data end in July 2025, and no model has been scored on anything later. The target is built from daily data and is far noisier than realised variance from intraday prices, so many differences between models stay inside the noise. No model foresaw the size of March 2020 or April 2025, and the 80% bands missed half of the six example weeks, each one a shock that kept building. The VIX and headline sentiment were left out for licence reasons, and the macro and news signals that could be used added nothing. The strategy results ignore costs, dividends and taxes and rest on one decade. Intraday data, a loss built around the sizing decision, fatter tailed quantiles for value at risk, an average of ridge and FIAPARCH and fine tuning a pretrained model on these series are the open next steps.

Nothing in this project is investment advice. The notebooks describe past data and models, and no forecast or strategy here should be the basis of a decision to buy or sell anything.
