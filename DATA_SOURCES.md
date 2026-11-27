# Data sources

Every file in `data/` ends on or before 11 July 2025 and was built from sources accessed between 15 and 17 July 2025. All three files use LF line endings and are committed, so the notebooks run offline. The pretrained models used by some notebooks are model weights and not data, and the last section covers the weights. When the environment moved to packages published by 20 January 2026, 20 June 2026, 25 July 2026 and 15 November 2026, the data were left unchanged, so every notebook still scores the same 549 weeks and any change in a result comes from the packages or the models.

## Daily returns and range variance (`daily_returns.csv`)

| | |
|---|---|
| File | `data/daily_returns.csv`, 20,652 rows and 4 columns, 610,431 bytes, committed |
| Series | the S&P 500 index (`^GSPC`, stored as `SPX`), NVIDIA (`NVDA`), JPMorgan Chase (`JPM`) and Exxon Mobil (`XOM`) |
| Period | 3 January 2005 to 11 July 2025, 5,163 trading days for each series |
| Built from | daily open, high, low, close and adjusted close from Yahoo Finance, downloaded with the `yfinance` package on 16 July 2025 |
| Terms | Yahoo's terms of service do not allow the prices to be redistributed, so no price is committed. The file holds two series computed from the prices |
| SHA 256 | `82fb85512ee017de63f9cec88097c48556d0eadd93722559b4f3b421ed4cc581` |

| Column | Meaning |
|---|---|
| `date` | the trading day, `YYYY-MM-DD` |
| `ticker` | `SPX`, `NVDA`, `JPM` or `XOM` |
| `ret` | 100 times the log change of the adjusted close from the previous trading day, in percent, rounded to 4 decimals. The adjusted close includes dividends and splits |
| `range_var` | the Garman and Klass variance of the day in percent squared, 10,000 times (0.5 (ln H − ln L)² − (2 ln 2 − 1)(ln C − ln O)²) from the unadjusted open, high, low and close, floored at zero and rounded to 4 decimals |

The returns of 3 January 2005 use the close of 31 December 2004, which is why the download starts in October 2004. The range variance never hits the floor in this sample. The cumulative sum of the returns gives a price index up to an unknown scale, and the machine learning notebooks build the moving averages, Bollinger bands and RSI from that index. Since those indicators are ratios, the missing scale leaves each one unchanged.

The prices can be fetched again with one line from the project folder. It writes the raw prices to `data/raw/`, which git ignores.

```bash
mkdir -p data/raw && uv run --with yfinance python -c "import yfinance as yf; [yf.download(t, start='2004-10-01', end='2025-07-12', auto_adjust=False, multi_level_index=False).to_csv(f'data/raw/{t.strip(\"^\")}.csv') for t in ['^GSPC', 'NVDA', 'JPM', 'XOM']]"
```

Yahoo restates the adjusted close for later dividends, so a later download gives the same returns only up to small differences on dividend dates.

## Macro and news uncertainty series (`macro_daily.csv`)

| | |
|---|---|
| File | `data/macro_daily.csv`, 5,421 weekday rows and 6 columns, 218,427 bytes, committed |
| Period | 1 October 2004 to 11 July 2025 |
| Source | FRED, Federal Reserve Bank of St. Louis, through `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<series>`, accessed 15 July 2025 |
| SHA 256 | `6bf22163ae8a99794760f9a5ad1ac8d5e17289be03e3a7abb0644cfe99ba7c81` |

| Column | FRED series | Original source | Terms on FRED |
|---|---|---|---|
| `treasury_10y` | `DGS10`, 10 year Treasury constant maturity yield, percent | Board of Governors of the Federal Reserve System, H.15 | Public Domain, citation requested |
| `tbill_3m` | `DTB3`, 3 month Treasury bill secondary market rate, percent | Board of Governors of the Federal Reserve System, H.15 | Public Domain, citation requested |
| `dollar_index` | `DTWEXBGS`, nominal broad US dollar index, starts 2 January 2006 | Board of Governors of the Federal Reserve System, H.10 | Public Domain, citation requested |
| `wti_oil` | `DCOILWTICO`, West Texas Intermediate crude oil spot price, dollars a barrel | US Energy Information Administration | Public Domain, citation requested |
| `epu_news` | `USEPUINDXD`, daily news based Economic Policy Uncertainty index for the US | Baker, Bloom and Davis, policyuncertainty.com | Public Domain, citation requested on FRED. The source site licenses its data under CC BY 4.0 |

Weekend rows were dropped, and a blank cell is a holiday or a day the source did not publish. The notebook carries each value forward to the next trading day and lags every series by one trading day, because FRED posts each daily value after the day it describes. The authors of the uncertainty index revise the last 30 days of data at each update, so values near the end of the file can differ slightly in a later download. The index is cited as Baker, S. R., Bloom, N. and Davis, S. J. (2016), Measuring Economic Policy Uncertainty, Quarterly Journal of Economics 131(4), 1593 to 1636.

Several series were checked and left out because of the terms attached to each. The VIX (`VIXCLS`) is copyrighted by Cboe and appears on FRED with the note that it is reprinted with permission, and the Chicago Fed's National Financial Conditions Index (`NFCI`) and the St. Louis Fed's Financial Stress Index (`STLFSI4`) are marked as copyrighted with citation required. The ICE BofA credit spreads on FRED carry ICE's copyright.

## Event calendar (`events.csv`)

| | |
|---|---|
| File | `data/events.csv`, 410 rows and 4 columns, 14,751 bytes, committed |
| FOMC meetings | the 164 scheduled meetings of the Federal Open Market Committee from February 2005 to June 2025, read from the Federal Reserve Board's meeting calendars at `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm` and the yearly historical pages, accessed 17 July 2025. The Board's website content is in the public domain |
| Earnings releases | 82 quarterly results releases each for NVIDIA, JPMorgan Chase and Exxon Mobil from January 2005 to May 2025, taken from SEC EDGAR as Form 8-K filings with item 2.02, Results of Operations and Financial Condition, through `https://data.sec.gov/submissions/`, accessed 17 July 2025. EDGAR data are US government records in the public domain |
| SHA 256 | `f69c917fbb74b38e493946bdf231521ec5687bada8369c8e538d75d96aea9d5b` |

| Column | Meaning |
|---|---|
| `date` | the meeting day, the second day of a two day meeting, or the day the filing was accepted |
| `event` | `FOMC` or `earnings` |
| `ticker` | `ALL` for FOMC meetings, otherwise the company |
| `timing` | `before open`, `during session` or `after close`, from EDGAR's acceptance time in New York. FOMC statements come out during the session |

A company can file more than one 8-K with item 2.02 in a quarter, for example Exxon Mobil's notes on the coming results early in the quarter's first month. The last such filing in each calendar quarter is kept as the results release. The minutes links give one date per scheduled meeting, plus the unscheduled meeting of 15 March 2020, which replaced the scheduled March meeting that year. The June 2008 meeting has no minutes link on the 2008 page and was added from the same page's statement link. Release dates are announced weeks in advance, so a flag for a release in the coming week uses only information available at the forecast origin.

## What the data cannot show

The weekly realised variance is the sum of five squared daily returns. Studies of realised volatility usually build it from prices every five minutes, which are not freely available, so the target here is much noisier than in that literature, and the range variance is the main help against that noise.

Four series cover one index and three very large American companies. The results say nothing about small companies, other markets or other horizons than a week.

No archive of dated news headlines with terms that allow redistribution was found for the period, so the question of headline sentiment is answered with the newspaper based uncertainty index and nothing finer.

## Pretrained models

The pretrained models are downloaded from Hugging Face into the local cache on the first run, each pinned to a revision published before the cutoff of the environment that first used it, 18 July 2025 for Chronos-Bolt, TimesFM 2.0 and TabPFN, 20 January 2026 for Chronos-2 and 20 June 2026 for TimesFM 2.5. The weights are not committed.

| Model | Repository and revision | Licence |
|---|---|---|
| Chronos-Bolt tiny and small | `amazon/chronos-bolt-tiny` at `059e58e2d88886bc5254bceb365ffe5c71bcc261`, `amazon/chronos-bolt-small` at `05b69b577bfe378003fc7b347058d99d2273e5f1` | Apache 2.0 |
| TimesFM 2.0, 500M parameters | `google/timesfm-2.0-500m-pytorch` at `dc2443792ce5516872b89b37cf1bc058c3bf0c10` | Apache 2.0 |
| Chronos-2, 120M parameters | `amazon/chronos-2` at `0f8a440441931157957e2be1a9bce66627d99c76`, a revision of 6 January 2026 | Apache 2.0 |
| TimesFM 2.5, 231M parameters | `google/timesfm-2.5-200m-pytorch` at `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`, a revision of 2 October 2025 | Apache 2.0 |
| TabPFN v2 regressor | `Prior-Labs/TabPFN-v2-reg` at `213f8e38ec399a2a385fa46cab6f22b95cd90de8`, file `tabpfn-v2-regressor.ckpt` | Prior Labs License 1.1, Apache 2.0 with an added attribution requirement |
