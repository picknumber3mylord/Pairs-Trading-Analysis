# Connected pairs trading project

## Change Log
No changes to analysis as of presentation due date: 12/3/2026 7pm.

## Directions for running the analysis

Download the repository 
```sh
git clone https://github.com/picknumber3mylord/Pairs-Trading-Analysis.git
cd Pairs-Trading-Analysis
```

Run from this directory. Python 3.11–3.13 recommended. Data acquisition should take several minutes and result in a 1.32 GB .pkl file. Look at data disclaimer below.

```sh
python -m pip install -r requirements.txt
python project_data_acquisition.py --username YOUR_WRDS_USERNAME
python prep.py
python calibrate.py
python pipeline.py
python pipeline.py nospac
python pipeline.py nosamecompany
python pipeline.py spreadstop
python pipeline.py cost20
python pipeline.py quoted
python pipeline.py nextday
python tables.py
python figures.py
python example.py
```

## Data Access and Disclaimer
This project uses historical equity data from the CRSP database accessed through Wharton Research Data Services (WRDS). Due to licensing and data redistribution restrictions, the underlying datasets are not included in this repository.

To reproduce our analysis, users must have an active WRDS account with authorized access to CRSP through a subscribing institution. Eligible users can obtain the required data at [wrds.wharton.upenn.edu](https://wrds.wharton.upenn.edu/) and follow the data acquisition and preprocessing procedures provided in this repository.

Users are responsible for complying with all applicable WRDS and CRSP licensing agreements, including restrictions on unauthorized sharing and redistribution of proprietary data.

## Notes

Acquisition uses legacy CRSP `dsf`, dated `msenames`, and `dsi` (S&P 500 index return). Requires WRDS access to those tables. The default final cohort starts July 2023, so its six-month trading window ends December 2023. Raw cache: `data/crsp_data.pkl`, a dictionary with `first_day`, `last_day`, `data`. The lookup is `data/permno_lookup.pkl`. No credentials are embedded. Use `--audit` for the original missing-price audit. Existing notebook caches can be used with `python prep.py --input /path/to/crsp_data.pkl` if they contain all required columns; otherwise refresh acquisition. Only load trusted pickle files.

Prep maps legacy column names to the analysis schema, writes `data/crsp_daily.parquet` and `data/example.csv`. It does not apply formation filters globally. The original engine screens each window, ranks by dollar volume, uses 20 pairs, and retains its original execution and return conventions. Legacy CRSP and CIZ returns need not match exactly. Recheck all results and calibration; calibration reports its chosen parameters but does not automatically change the frozen constants in pipeline.py.

Main run retains SPACs for comparability; `nospac` excludes dated SIC 6770 on any formation day, without current SEC codes or price heuristics. It is a post-hoc robustness run. Same-company exclusion remains an optional original robustness run using the original PERMCO convention. The optional `industry` run still requires the external SEC and FF48 files listed in ORIGINAL_README.md; run `python industry.py` then `python pipeline.py industry`. It uses current SEC industry codes, not point-in-time industry classification. Other runs do not need those files.

Outputs: `output/monthly_returns.csv` (calendar-month strategy returns), `output/cohort_monthly_returns.csv` (each cohort and month), `output/window_specs.csv` (six-month returns), `output/trades.csv`, `results/tables/`, `results/figures/`. Original employed-capital denominator is pairs that traded at least once in the six-month window; the original daily in-use measure is separate. Original limitations (including delisting handling, execution timing and financing) remain; see ISSUES.md and ORIGINAL_README.md for historical documentation, not current setup instructions.
