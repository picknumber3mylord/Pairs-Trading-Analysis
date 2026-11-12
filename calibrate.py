import os

import numpy as np
import pandas as pd

import pipeline as pl

HL_QUANTILES = [0.2, 0.4, 0.6, 0.8]
STOP_MULTS = [1.0, 2.0, 3.0, 4.0, 6.0]
OUT_PATH = "results/calibration.txt"


def evaluate(windows, pick):
    months, pairs, deployed = [], [], []
    for w in windows:
        idx, key = pick(w["cand"])
        net, gross, held = pl.portfolio(idx, w["sims"][key])
        months.append(pl.to_monthly(w["dates"], net, gross))
        pairs.append(len(idx))
        deployed.append(held.mean())
    m = pd.concat(months).groupby(level=0).mean()
    return {
        "mean_monthly_net_bps": 1e4 * m["net"].mean(),
        "mean_monthly_gross_bps": 1e4 * m["gross"].mean(),
        "sharpe_net": pl.sharpe(m["net"]),
        "sharpe_gross": pl.sharpe(m["gross"]),
        "avg_pairs_selected": np.mean(pairs),
        "avg_capital_deployed": np.mean(deployed),
    }


def main():
    R, DV, HS, PC, dates, permnos = pl.load_data()
    windows = []
    for start in pl.period_starts("dev"):
        w = pl.form_window(R, DV, HS, PC, dates, permnos, start, pl.N_STOCKS)
        w["sims"] = {m: pl.trade_window(w, m)[0] for m in [None] + STOP_MULTS}
        del w["Rt"], w["Ht"]
        windows.append(w)
        print(start, flush=True)

    cands = pd.concat([w["cand"] for w in windows])
    accepted_hl = cands.loc[cands["pval"] < pl.COINT_P, "half_life"]
    rows = [{"grid": "reference", "value": np.nan, **evaluate(windows, lambda c: (pl.select(c)["coint"][0], None))}]
    for q in HL_QUANTILES:
        cutoff = round(accepted_hl.quantile(q), 1)
        rows.append({"grid": f"half_life_cutoff_q{q:.1f}", "value": cutoff, **evaluate(windows, lambda c: (pl.select(c, cutoff)["coint_hl"][0], None))})
    for mult in STOP_MULTS:
        rows.append({"grid": "stop_mult", "value": mult, **evaluate(windows, lambda c: (pl.select(c)["coint"][0], mult))})
    table = pd.DataFrame(rows)

    hl_rows = table[table["grid"].str.startswith("half_life")]
    stop_rows = table[table["grid"] == "stop_mult"]
    best_hl = hl_rows.loc[hl_rows["sharpe_net"].idxmax(), "value"]
    best_mult = stop_rows.loc[stop_rows["sharpe_net"].idxmax(), "value"]

    text = "\n\n".join([
        "Calibration on development windows only (trading starts 2010-01 to 2018-07)",
        "Criterion: highest net Sharpe ratio of monthly returns on committed capital",
        "Half-life grid: quantiles of the half-life of cointegrated candidates, cointegration spec without time stop",
        "Stop grid: multiples of half-life, cointegration spec without half-life filter",
        "Half-life of cointegrated candidates (trading days)\n" + accepted_hl.replace(np.inf, np.nan).describe(percentiles=[0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9]).to_string(float_format=lambda v: f"{v:.2f}"),
        f"Cointegrated candidates with no mean reversion (infinite half-life): {int(np.isinf(accepted_hl).sum())}",
        pl.fmt(table.set_index("grid")),
        f"Frozen: MAX_HALF_LIFE = {best_hl}, STOP_MULT = {best_mult}",
    ]) + "\n"
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    table.to_csv(OUT_PATH.replace(".txt", ".csv"), index=False)
    with open(OUT_PATH, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
