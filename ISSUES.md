# Open issues

Things that need a second look before we trust the results, most important first. Add a line under an issue if you check it, and put your name on it. Delete an issue once it is resolved.

## 1. SPACs drive the 2019–2023 profit

**Status:** open, the main run still includes SPACs

SPACs (blank-check shells) sit near their $10 trust value until they merge, so their price lines are almost flat. The distance ranking treats two SPACs as a near-perfect pair. In 2021–2023 they crowd the top of the ranking (98% of distance trades in windows starting in 2022). Without them (`pipeline.py nospac`), distance falls from +10.9 to +0.7 bp a month in 2019–2023, while cointegration keeps +10.1 bp (t = 1.2, not significant). No 2010–2018 trades are affected.

Our costs also flatter them. Quoted half-spreads on SPAC legs average 18 bp against our flat 10 bp, and SPACs are often hard to short, which our 0.5% borrow fee ignores.

Rad, Low and Faff (2016) don't deal with this because their sample ends in 2014.

**What would close it.** Exclude SPACs with a concrete identifier: CRSP's dated SIC code 6770 ("blank checks") during the formation year, backed up by the $10 price pattern. This needs one WRDS pull of PERMNO, date range and SIC code from CRSP's name history for 2009–2023. `pipeline.py nospac` already exists but relies on names and today's SIC codes, which miss SPACs that have since merged.

**Reviewer:** _unassigned_

## 2. The time stop was tuned on 2010–2018, and no stop beat every stop

**Status:** open, needs a sentence in the slides

`calibrate.py` picked 4× the half-life as the best stop on 2010–2018, so the time-stop and combined results for those years are in-sample. Using no stop at all scored better than every stop length tried (net Sharpe −0.08 against −0.24 for 4×).

**Reviewer:** _unassigned_

## 3. The half-life doesn't predict how long trades take

**Status:** open, worth discussing in the results

The median half-life of cointegrated pairs is about 5 trading days, but the average trade lasts about 45 days. The 2–30 day filter barely binds. It removes about 5% of the pairs that pass the cointegration test in 2010–2018 and about 21% in 2019–2023 (Table 4).

**Reviewer:** _unassigned_

## 4. Limitations to state

These don't need fixing, but the slides or report should say them.

- No delisting returns. A stock that stops trading is closed at its last price. Rad et al. don't say how they handle this.
- Costs are a flat 10 bp per leg plus a 0.5% borrow fee. Table 10 also shows doubled costs (20 bp and 1%: every strategy loses money) and quoted closing half-spreads (about 3 bp in 2010–2018: returns turn positive, but quotes leave out commissions and market impact). We have no borrow data.
- The main run trades at the same close as the signal. `pipeline.py nextday` waits one day: the gross return per trade falls from 0.43% to about 0.01%, and every strategy loses money in both periods (Table 10). Much of the same-day profit may be closing-price bounce that a trader could not capture.
- A trade closed by the time stop counts as a failure, so convergence rates under the stop aren't comparable with the others.
- The cointegration test regresses the lower-PERMNO stock on the other. A borderline pair could pass one way and fail the other.
- Jan–May 2010 and Jan–May 2019 have fewer than six overlapping portfolios.
- The industry and `nospac` robustness runs use today's SEC industry codes.

## 5. Housekeeping

- `data/name_spells.csv` (used by `nospac`) has no script that creates it.
- `RAW_PATH` in `prep.py` and `industry.py` is an absolute path on one laptop.
- The experimental Timestral section at the end of `notebook.ipynb` was not updated and will not run.
- The change log must note 20 pairs instead of the Midpoint Review's 30.
