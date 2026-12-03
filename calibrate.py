import os

import numpy as np
import pandas as pd

import pipeline as pl

STOP_MULTS = [1.0, 2.0, 3.0, 4.0, 6.0]
STOP_SDS = [3.0, 4.0, 5.0, 6.0]
OUT_PATH = "output/calibration.txt"


def evaluate(windows, mult):
    months, pairs, deployed = [], [], []
    for w in windows:
        ranks = pl.select(w["cand"])["coint"][0]
        net, gross, held = pl.portfolio(ranks, w["sims"][mult], len(w["dates"]))
        months.append(pl.to_monthly(w["dates"], net, gross))
        pairs.append(len(ranks))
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
    D = pl.load_data()
    windows = []
    for start in pl.period_starts("dev"):
        w = pl.form_window(D, start, pl.N_STOCKS)
        ranks = pl.select(w["cand"])["coint"][0]
        w["sims"] = {m: pl.trade_pairs(w, ranks, "coint", m)[0] for m in [None] + STOP_MULTS}
        w["sims"].update({("sd", k): pl.trade_pairs(w, ranks, "coint", None, k)[0] for k in STOP_SDS})
        del w["Rt"], w["cal"]
        windows.append(w)
        print(start, flush=True)

    cands = pd.concat([w["cand"] for w in windows])
    accepted_hl = cands.loc[cands["pval"] < pl.COINT_P, "half_life"]
    rows = [{"stop": "none", "value": np.nan, **evaluate(windows, None)}]
    rows += [{"stop": "time (x half-life)", "value": m, **evaluate(windows, m)} for m in STOP_MULTS]
    rows += [{"stop": "spread (SDs)", "value": k, **evaluate(windows, ("sd", k))} for k in STOP_SDS]
    table = pd.DataFrame(rows)
    best = lambda kind: table[table["stop"] == kind].sort_values("sharpe_net").iloc[-1]["value"]
    best_mult, best_sd = best("time (x half-life)"), best("spread (SDs)")

    text = "\n\n".join([
        "Calibration on development windows only (trading starts 2010-01 to 2018-07)",
        "Criterion: highest net Sharpe ratio of monthly returns on committed capital",
        "Grid: cointegration strategy with no stop, a time stop (multiple of the half-life) or a spread stop (close beyond k formation SDs)",
        f"The half-life filter is fixed at {pl.HALF_LIFE_RANGE[0]:g} to {pl.HALF_LIFE_RANGE[1]:g} trading days (Midpoint Review) and is not tuned",
        "Half-life of cointegrated candidates (trading days)\n" + accepted_hl.replace(np.inf, np.nan).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string(float_format=lambda v: f"{v:.2f}"),
        f"Cointegrated candidates with no mean reversion (infinite half-life): {int(np.isinf(accepted_hl).sum())}",
        pl.fmt(table.set_index(["stop", "value"])),
        f"Frozen: STOP_MULT = {best_mult} (main time stop), STOP_SD = {best_sd} (spread-stop robustness run)",
    ]) + "\n"
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
