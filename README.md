# Pairs trading with a cointegration filter

QMIM Fall 2026, Group 3. This repo tests whether a cointegration test picks stock pairs that converge more reliably and profitably than simple distance-based pairs, and whether filtering by mean-reversion speed or adding a time stop helps after costs. The research question and hypotheses are in `proposal.md`.

The design follows Rad, Low and Faff (2016) wherever possible. Two versions of the code exist, `pipeline.py` (plain Python) and the team notebook `notebook.ipynb`. On the same data they give identical results: all 840 monthly returns and all 28,531 trades match (checked Dec 2, 2026).

## The big picture

The code is seven Python scripts that run in order. Each one saves its output, and the next one picks it up.

1. **`prep.py`** cleans the raw CRSP download. It keeps common stocks on NYSE, AMEX and Nasdaq from 2009 to 2023 and saves them in a fast file format. It also saves a small 100-stock sample for the demo.
2. **`industry.py`** figures out each stock's industry from SEC filings. Only the same-industry robustness run needs it.
3. **`calibrate.py`** tunes the one setting that needs tuning, the length of the time stop, using only 2010 to 2018. It tried 1, 2, 3, 4 and 6 times the half-life and kept the one with the best Sharpe ratio after costs, which was 4. For the appendix comparison it also picks the width of a conventional spread stop the same way (6 SDs).
4. **`pipeline.py`** is the main engine. It runs all five strategies and all the tests.
5. **`tables.py`** turns the raw outputs into the presentation tables.
6. **`figures.py`** draws the presentation charts.
7. **`example.py`** runs one window on the small sample and prints every step. It's useful for explaining the method.

`notebook.ipynb` is the team notebook rewritten to the same design. It does what `pipeline.py` does, in notebook form, and reads the same data file.

## What the main engine does

Every month from 2010 to 2023, it builds a new portfolio in eight steps.

1. It looks back 12 months to find pairs (formation) and then trades them for the next 6 months (trading).
2. It screens stocks using formation data only, following Rad et al. A stock must trade above $1 on every day, have a return and positive volume on every day, and not be in the smallest 10% by market cap on the last formation day. It keeps at most the 3,000 most heavily traded stocks that pass, which in practice only binds in 2023. Nothing from the trading period is used, so nothing leaks from the future.
3. It turns each stock's returns into a price line that starts at $1. Then it ranks every pair by how closely the two lines tracked each other, the sum of squared differences.
4. Walking down that ranking, it runs a cointegration test on each pair, using the price lines themselves (not logs). For each pair it also estimates the hedge ratio β, how fast the cointegration spread closes (the half-life), and how much the spread and the plain gap usually move. It stops once 20 pairs have passed and it has also seen 20 that failed, for the comparison in step 8.
5. Each strategy picks 20 pairs.
   - **Distance** takes the 20 closest.
   - **Cointegration** takes the first 20 that pass the test.
   - **Half-life** also requires a half-life between 2 and 30 trading days.
   - **Time stop** trades the cointegration pairs but closes any trade still open after 4 times the half-life.
   - **Combined** uses both rules.
6. It trades day by day at the close.
   - Distance pairs trade the plain gap between the two price lines, which restart at $1 when trading begins. When the gap is wider than 2 times its formation-period SD, it buys $1 of the cheap stock and shorts $1 of the expensive one.
   - Cointegration pairs trade the cointegration spread, stock A minus (α + β times stock B), as in Rad et al. When it is more than 2 formation SDs from its mean, it trades $1 of A against $β of B.
   - A trade closes when the spread crosses back to zero, at the time stop, on the last day either stock has a return, or when the 6 months end. A pair can trade more than once.
   - Each leg pays 10 bp of its opening value when the trade opens and again when it closes. The short side pays a 0.5% a year borrow fee by calendar day.
7. It turns everything into monthly returns. Six portfolios run at any time, so each month's return is their average.
8. It runs the statistical tests. The strategies are compared on monthly returns. Separately, the first 20 pairs the test accepts and the first 20 it rejects are all traded the same way (the distance rule, no stop) and compared. The tests use Newey-West errors because overlapping portfolios make months correlated.

## Where the results go

`results/` holds only what goes into the slides and report:

- `results/tables.txt` has every table in one readable file, with a note under each title.
- `results/tables/` has the same tables as CSVs:
  1. core results, the five strategies plus the hypothesis tests
  2. month by month (2a) and year by year (2b)
  3. costs and break-even cost
  4. what the pair-selection filters keep
  5. accepted vs rejected pairs
  6. trade statistics, including days to converge
  7. risk (drawdown, positive months, S&P 500 beta)
  8. robustness runs
  9. appendix: our time stop against a conventional spread stop
  10. implementation economics: returns before costs, at base costs, at doubled costs, at quoted bid-ask spreads, and with trades one day after the signal
- `results/figures/` has the charts.

`output/` holds the raw code outputs (every trade, every monthly return, every tested pair), the calibration grid and the one-window demo. Nobody needs to open it. `tables.py` and `figures.py` read from it.

---

## Setup (technical, for whoever runs this, human or agent)

### Environment

Tested with Python 3.13.2 on macOS. Packages and the versions used:

| Package | Version |
|---|---|
| pandas | 2.2.3 |
| numpy | 2.2.3 |
| scipy | 1.15.2 |
| statsmodels | 0.14.4 |
| pyarrow | 22.0.0 |
| matplotlib | 3.10.1 (figures only) |

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pandas==2.2.3 numpy==2.2.3 scipy==1.15.2 statsmodels==0.14.4 pyarrow==22.0.0 matplotlib==3.10.1
```

Everything else is standard library. No random seeds are needed, since nothing in the pipeline is random.

Run every script from the repo root. Paths are relative to it (`data/`, `output/`, `results/`), except the raw CRSP path noted below.

### Data inputs

`data/`, `output/` and `results/` are gitignored. These inputs must be in place before running.

| Input | Path the code expects | Source | Used by |
|---|---|---|---|
| Raw CRSP daily stock file (CSV, about 4.2 GB) | `RAW_PATH` in `prep.py` and `industry.py`, currently `/Users/davidli/Downloads/cyqdjvzj3a9x9p4v.csv` | WRDS, CRSP daily stock file (CIZ / v2 format). A zipped copy is in the group Drive folder `QMIM Final Project/Data/cyqdjvzj3a9x9p4v_csv.zip`. | `prep.py`, `industry.py` |
| SEC company submissions bulk file | `data/sec/submissions/submissions.zip` (about 1.5 GB) | SEC EDGAR bulk data, `submissions.zip` | `industry.py` |
| SEC ticker map | `data/sec/tickers/company_tickers.json` | SEC, `company_tickers.json` | `industry.py` |
| Fama-French 48 industry definitions | `data/ff48/Siccodes48.zip` | Kenneth French data library, `Siccodes48.zip` | `industry.py` |
| CRSP issuer-name spells | `data/name_spells.csv` (columns `PERMNO, IssuerNm, start, end`) | Built from the raw CRSP file's `IssuerNm` by date. **No script in the repo creates this file yet.** | `pipeline.py nospac` only |

`prep.py` writes `data/crsp_daily.parquet` with `PERMNO, PERMCO, Ticker, PrimaryExch, DlyCalDt, DlyPrc, DlyRet, DlyVol, DlyBid, DlyAsk, ShrOut`. Shares outstanding (`ShrOut`, in thousands) is needed for the market-cap screen.

The raw CRSP extract contains one row per stock per day with these columns:
`PERMNO SecurityEndDt HdrCUSIP PrimaryExch USIncFlg IssuerType SecurityType SecuritySubType ShareType DelActionType DelStatusType DelReasonType DelPaymentType Ticker PERMCO IssuerNm DlyCalDt DlyDelFlg DlyPrc DlyPrcFlg DlyRet DlyVol DlyBid DlyAsk ShrOut DlyCumFacPr ewretx sprtrn`.
Every security in it is `SecurityType=EQTY`, `SecuritySubType=COM`, `ShareType=NS`, `IssuerType=CORP`, so it holds ordinary common stock only. It has no delisting returns. `ewretx` and `sprtrn` are market index returns and are not used yet.

If the raw CSV lives somewhere else, edit `RAW_PATH` at the top of `prep.py` and `industry.py`.

### Run order

```bash
python prep.py              # raw CSV -> data/crsp_daily.parquet, data/example.csv (about 30 s)
python industry.py          # -> data/industry.csv (needed for the industry and nospac runs)
python calibrate.py         # development period only -> output/calibration.txt (a few minutes)
python pipeline.py          # main run -> output/ (a few minutes)
python pipeline.py industry         # robustness: same-industry pairs -> output/robustness/industry/
python pipeline.py nospac           # robustness: SPACs excluded -> output/robustness/nospac/
python pipeline.py nosamecompany    # robustness: no pairs of two share classes of one company -> output/robustness/nosamecompany/
python pipeline.py spreadstop       # appendix: time stop replaced by a spread stop -> output/robustness/spreadstop/
python pipeline.py cost20           # costs: 20 bp per leg each way and a 1% borrow fee -> output/robustness/cost20/
python pipeline.py quoted           # costs: each leg pays its closing quoted half-spread (CRSP bid/ask) -> output/robustness/quoted/
python pipeline.py nextday          # timing: every open and close one trading day after the signal -> output/robustness/nextday/
python tables.py            # tables -> results/tables/, results/tables.txt (needs the runs above)
python figures.py           # charts -> results/figures/ (needs tables.py)
python example.py           # one-window demo -> output/example_output.txt
```

`calibrate.py` only prints and saves its chosen value. It is not written back automatically. The frozen value is hard-coded at the top of `pipeline.py` as `STOP_MULT = 4.0` (and in the notebook's settings cell). Do not change it for the out-of-sample run.

Robustness arguments can be combined, and the output folder is named after the sorted arguments joined by `_`.

### Running the notebook

`notebook.ipynb` reads `data/crsp_daily.parquet` when `LOCAL_DATA` points to it (the default, relative to the repo root). Set `LOCAL_DATA = None` to download from WRDS instead. Its settings cell holds the same values as `pipeline.py`. A full run takes about 13 minutes. The experimental Timestral section at the end has not been updated and will not run as is.

### Key parameters (top of `pipeline.py`)

| Name | Value | Meaning |
|---|---|---|
| `FORM_MONTHS`, `TRADE_MONTHS` | 12, 6 | Formation and trading window lengths |
| `MIN_PRICE` | 1.0 | Screen: price at least $1 on every formation day |
| `SIZE_CUTOFF` | 0.10 | Screen: drop the bottom 10% by market cap on the last formation day |
| `N_STOCKS` | 3000 | Most stocks kept after the screens, ranked by formation dollar volume |
| `N_PAIRS` | 20 | Pairs traded per portfolio |
| `N_CANDIDATES` | 1500 | How far down the distance ranking the cointegration search may go |
| `N_COMPARE` | 20 | Accepted and rejected pairs each, used for the accepted-vs-rejected comparison |
| `ENTRY_SD` | 2.0 | Entry threshold in formation-period SDs of the traded spread |
| `COINT_P` | 0.05 | Engle-Granger p-value cutoff |
| `HALF_LIFE_RANGE` | (2, 30) | Half-life filter in trading days |
| `STOP_MULT` | 4.0 | Time stop as a multiple of the half-life (calibrated) |
| `STOP_SD` | 6.0 | Spread stop width in formation SDs, used only by the `spreadstop` run (calibrated) |
| `FIXED_COST` | 0.001 | Cost per leg, at open and again at close, as a share of the leg's opening value |
| `BORROW_FEE` | 0.005 | Annual borrow fee on the short leg's opening value, charged by calendar day |
| `NW_LAGS` | 6 | Newey-West lags |
| `PERIODS` | dev 2010-01 to 2018-07, oos 2019-01 to 2023-07 | Portfolio start months for each sample |

### Raw outputs (`output/`)

| File | Contents |
|---|---|
| `summary.txt` | Settings and a quick text summary of the main run |
| `monthly_returns.csv` | Monthly net and gross returns per strategy on committed, employed and in-use capital |
| `trades.csv` | Every trade of every strategy |
| `candidates.csv` | Every tested pair with distance rank, p-value, α, β, half-life and spread SDs |
| `candidate_trades.csv` | Every trade of the accepted-vs-rejected comparison pairs |
| `calibration.txt` | The time-stop and spread-stop grids on 2010–2018 |
| `example_output.txt` | The one-window demo |
| `robustness/<run>/` | `summary.txt`, `monthly_returns.csv` and `trades.csv` for each robustness run |

### Choices where Rad, Low and Faff (2016) are silent or differ

- **Delistings.** The paper doesn't say. We close at the last available price, since the data has no delisting returns.
- **Missing returns mid-window.** The paper doesn't say. A missing return counts as no change.
- **Cointegration spread in the trading period.** We keep the formation-period price lines so the formation mean and SD (their eq. 6) still apply. The paper only states the restart at $1 for the distance method.
- **Costs.** Fixed 10 bp per leg each way plus a 0.5% borrow fee (Midpoint Review), instead of their commission and market-impact estimates.
- **Half-life filter and time stop.** These are our additions and are not in the paper.

### Known gaps

- SPACs are not excluded in the main run. In 2021–2023 they crowd the top of the distance ranking and supply most of the out-of-sample profit. Quoted spreads for SPAC legs average about twice our 10 bp. `pipeline.py nospac` excludes them by name, current SIC code and the $10 price pattern. A cleaner identifier would be CRSP's dated SIC code 6770, which needs one extra WRDS download.
- `data/name_spells.csv` has no generating script.
- `RAW_PATH` is an absolute path on one laptop.
- Settings that differ from the Midpoint Review: 20 pairs instead of 30, following Rad et al. These belong in the change log.
