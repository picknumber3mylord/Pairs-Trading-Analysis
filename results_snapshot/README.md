# Results snapshot, December 3, 2026 (results freeze)

This folder is the frozen set of results presented on December 3, 2026. It was produced by the code on branch `david/results-freeze-2026-12-03` (commit `d446480`), running `pipeline.py`, then `tables.py`, then `figures.py` on the full CRSP sample from 2009 to 2023.

**Note:** the code files on `main` are an earlier version and differ from the code that produced these results (data preparation, SPAC exclusion rule, and the employed-capital definition). To reproduce these numbers, use the code on `david/results-freeze-2026-12-03`.

| Item | Contents |
| --- | --- |
| `tables/` | Tables 1 to 11 as CSV files |
| `tables.txt` | All tables in one text file, with notes |
| `figures/` | Figures 1 to 8 as PNG files |
| `run_summary.txt` | Settings and summary printed by the main pipeline run |

## How it was produced

- The main run (all five strategies, both periods) finished on Dec 3 at 15:59 ET, after the last change to `pipeline.py` (15:55 ET). The headline results match the code on `david/results-freeze-2026-12-03`.
- Tables were rebuilt at 17:24 ET and figures at 18:29 ET from those outputs. The only change after the 889d053 snapshot commit is the figure styling; no numbers changed.
- The robustness runs behind Tables 8 and 10 (doubled costs, quoted spreads, next-day execution, no SPACs, same-industry, no same-company pairs, spread stop) were run on Dec 2 and 3, before the last pipeline change. That change only redefined returns on employed capital (to Rad et al., eq. 14, monthly). Returns on committed capital, the headline measure, are unaffected. The employed-capital columns of the robustness runs still use the earlier per-window definition.

Raw CRSP data is licensed and is not included. To reproduce, place the CRSP extract where `prep.py` expects it and run `prep.py`, `pipeline.py` (plus its robustness options), `tables.py` and `figures.py` in that order.
