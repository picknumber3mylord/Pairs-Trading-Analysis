"""Presentation tables from the raw outputs in output/. Run after pipeline.py; writes results/tables/*.csv and results/tables.txt."""
import glob
import os

import numpy as np
import pandas as pd

import pipeline as pl

RAW = pl.OUT_DIR
OUT = "results"
TABLES = os.path.join(OUT, "tables")
SPECS = pl.SPECS
NAMES = {"distance": "Distance", "coint": "Cointegration", "coint_hl": "Half-life filter",
         "coint_stop": "Time stop", "combined": "Combined"}
SAMPLES = {"dev": "2010-2018", "oos": "2019-2023"}
TESTS = [("coint", "distance"), ("coint_hl", "coint"), ("coint_stop", "coint"), ("combined", "coint")]


def nw(x):
    x = pd.Series(x).dropna()
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    return pl.nw_test(x.to_numpy())


def load():
    monthly = pd.read_csv(os.path.join(RAW, "monthly_returns.csv"))
    trades = pd.read_csv(os.path.join(RAW, "trades.csv"))
    cands = pd.read_csv(os.path.join(RAW, "candidates.csv"))
    ctr = pd.read_csv(os.path.join(RAW, "candidate_trades.csv"))
    beta = cands.set_index(["start", "rank"])["beta"]
    trades["notional"] = np.where(trades["rule"] == "gap", 2.0, 1.0 + beta.reindex(pd.MultiIndex.from_frame(trades[["start", "rank"]])).abs().to_numpy())
    trades["transaction_cost"] = 2 * pl.FIXED_COST * trades["notional"]
    trades["borrow_cost"] = trades["gross"] - trades["net"] - trades["transaction_cost"]
    trades["converged"] = trades["reason"] == "converged"
    ctr["converged"] = ctr["reason"] == "converged"
    return monthly, trades, cands, ctr


def core_results(monthly):
    """Table 1: monthly returns of the five strategies and the hypothesis tests."""
    rows = []
    for period, label in SAMPLES.items():
        m = monthly[monthly["period"] == period]
        piv = m.pivot(index="month", columns="spec", values="net")
        for spec in SPECS:
            g = m[m["spec"] == spec]
            _, t, p = nw(g["net"])
            rows.append({"sample": label, "row": NAMES[spec], "months": len(g),
                         "mean_monthly_gross_bp": 1e4 * g["gross"].mean(), "mean_monthly_net_bp": 1e4 * g["net"].mean(),
                         "nw_t": t, "p_value": p, "annual_vol_pct": 100 * np.sqrt(12) * g["net"].std(),
                         "sharpe_net": pl.sharpe(g["net"])})
        for a, b in TESTS:
            mean, t, p = nw(piv[a] - piv[b])
            rows.append({"sample": label, "row": f"{NAMES[a]} minus {NAMES[b]}", "months": len(piv),
                         "mean_monthly_net_bp": 1e4 * mean, "nw_t": t, "p_value": p})
    return pd.DataFrame(rows)


def month_by_month(monthly):
    """Table 2a: net return of every strategy in every month (%)."""
    t = monthly.pivot(index="month", columns="spec", values="net")[SPECS].mul(100)
    t.columns = [NAMES[s] for s in SPECS]
    return t.reset_index()


def year_by_year(monthly):
    """Table 2b: compounded net return per calendar year (%)."""
    m = monthly.assign(year=monthly["month"].str[:4])
    t = m.groupby(["year", "spec"])["net"].apply(lambda r: (1 + r).prod() - 1).unstack()[SPECS].mul(100)
    t.columns = [NAMES[s] for s in SPECS]
    return t.reset_index()


def costs(monthly, trades):
    """Table 3: what costs take away, per trade and per month, and the break-even cost."""
    rows = []
    for period, label in SAMPLES.items():
        for spec in SPECS:
            t = trades[(trades["period"] == period) & (trades["spec"] == spec)]
            m = monthly[(monthly["period"] == period) & (monthly["spec"] == spec)]
            breakeven = (t["gross"].sum() - t["borrow_cost"].sum()) / (2 * t["notional"].sum())
            rows.append({"sample": label, "strategy": NAMES[spec], "trades": len(t),
                         "gross_per_trade_pct": 100 * t["gross"].mean(),
                         "transaction_cost_per_trade_pct": 100 * t["transaction_cost"].mean(),
                         "borrow_cost_per_trade_pct": 100 * t["borrow_cost"].mean(),
                         "net_per_trade_pct": 100 * t["net"].mean(),
                         "monthly_gross_bp": 1e4 * m["gross"].mean(),
                         "monthly_cost_bp": 1e4 * (m["gross"] - m["net"]).mean(),
                         "monthly_net_bp": 1e4 * m["net"].mean(),
                         "breakeven_cost_bp_per_leg_side": 1e4 * breakeven,
                         "assumed_cost_bp_per_leg_side": 1e4 * pl.FIXED_COST})
    return pd.DataFrame(rows)


def filters(cands):
    """Table 4: what each step of the pair selection keeps, averaged over portfolios."""
    c = cands.assign(fast=cands["accepted"] & cands["half_life"].between(*pl.HALF_LIFE_RANGE))
    w = c.groupby(["period", "start"]).agg(screened=("screened", "first"), universe=("universe", "first"),
                                           tested=("rank", "size"), accepted=("accepted", "sum"), fast=("fast", "sum"))
    w["pass_rate"] = w["accepted"] / w["tested"]
    w["fast_share_of_accepted"] = w["fast"] / w["accepted"]
    w["depth_for_20"] = c[c["accepted"]].groupby(["period", "start"])["rank"].apply(lambda r: r.sort_values().iloc[min(pl.N_PAIRS, len(r)) - 1] + 1)
    rows = []
    for period, label in SAMPLES.items():
        g = w.loc[period]
        rows.append({"sample": label, "portfolios": len(g),
                     "stocks_after_screens": g["screened"].mean(), "stocks_after_screens_min": g["screened"].min(),
                     "stocks_after_screens_max": g["screened"].max(), "stocks_used": g["universe"].mean(),
                     "closest_pairs_checked_to_find_20_cointegrated": g["depth_for_20"].mean(),
                     "share_passing_cointegration_pct": 100 * g["pass_rate"].mean(),
                     "share_of_passing_with_half_life_2_to_30_pct": 100 * g["fast_share_of_accepted"].mean()})
    return pd.DataFrame(rows)


def accepted_vs_rejected(cands, ctr):
    """Table 5: first 20 accepted vs first 20 rejected pairs, all traded with the distance rule and no stop."""
    pairs = []
    for (period, start), cand in cands.groupby(["period", "start"]):
        keep = cand[cand["rank"].isin(pl.compare_ranks(cand))]
        pairs.append(keep[["period", "start", "rank", "accepted"]])
    pairs = pd.concat(pairs, ignore_index=True)
    per_pair = ctr.groupby(["period", "start", "rank"]).agg(trades=("net", "size"), net_total=("net", "sum"))
    pairs = pairs.join(per_pair, on=["period", "start", "rank"]).fillna({"trades": 0, "net_total": 0.0})

    conv = ctr[ctr["converged"]]
    failed = ctr[~ctr["converged"]]
    measures = {
        "distance_rank": lambda p, t, c, f: p["rank"].mean(),
        "trades_per_pair": lambda p, t, c, f: p["trades"].mean(),
        "convergence_rate_pct": lambda p, t, c, f: 100 * t["converged"].mean(),
        "days_to_converge_mean": lambda p, t, c, f: c["days"].mean(),
        "days_to_converge_median": lambda p, t, c, f: c["days"].median(),
        "converged_within_10_days_pct": lambda p, t, c, f: 100 * (t["converged"] & (t["days"] <= 10)).mean(),
        "converged_within_20_days_pct": lambda p, t, c, f: 100 * (t["converged"] & (t["days"] <= 20)).mean(),
        "converged_within_40_days_pct": lambda p, t, c, f: 100 * (t["converged"] & (t["days"] <= 40)).mean(),
        "net_per_trade_pct": lambda p, t, c, f: 100 * t["net"].mean(),
        "net_converged_trade_pct": lambda p, t, c, f: 100 * c["net"].mean(),
        "net_failed_trade_pct": lambda p, t, c, f: 100 * f["net"].mean(),
        "net_per_pair_pct": lambda p, t, c, f: 100 * p["net_total"].mean(),
    }
    rows = []
    for period, label in SAMPLES.items():
        groups = {}
        for acc in (True, False):
            sel = lambda d: d[(d["period"] == period) & (d["accepted"] == acc)]
            groups[acc] = (sel(pairs), sel(ctr), sel(conv), sel(failed))
        for acc, name in ((True, "accepted"), (False, "rejected")):
            rows.append({"sample": label, "group": name, **{k: f(*groups[acc]) for k, f in measures.items()}})
        # test: per-portfolio difference, Newey-West t-stat
        diff, tstat = {}, {}
        for k, f in measures.items():
            per = {}
            for acc in (True, False):
                p, t, c, fl = groups[acc]
                per[acc] = pd.Series({s: f(p[p["start"] == s], t[t["start"] == s], c[c["start"] == s], fl[fl["start"] == s])
                                      for s in sorted(p["start"].unique())})
            mean, t, _ = nw((per[True] - per[False]).dropna())
            diff[k], tstat[k] = mean, t
        rows.append({"sample": label, "group": "difference", **diff})
        rows.append({"sample": label, "group": "nw_t", **tstat})
    return pd.DataFrame(rows)


def trade_stats(trades, monthly):
    """Table 6: how trades behave (Rad, Low and Faff 2016, Table 5 style)."""
    cal = pd.read_parquet(pl.DATA_PATH, columns=["DlyCalDt"])["DlyCalDt"].drop_duplicates().sort_values()
    month_days = cal.dt.to_period("M").value_counts()
    rows = []
    for period, label in SAMPLES.items():
        starts = pl.period_starts(period)
        slot_days = pl.N_PAIRS * sum(month_days.reindex(pd.period_range(s, s + pl.TRADE_MONTHS - 1, freq="M")).sum() for s in starts)
        for spec in SPECS:
            t = trades[(trades["period"] == period) & (trades["spec"] == spec)]
            c = t[t["converged"]]
            rows.append({"sample": label, "strategy": NAMES[spec], "trades": len(t),
                         "trades_per_pair": len(t) / (pl.N_PAIRS * len(starts)),
                         "time_in_market_pct": 100 * t["days"].sum() / slot_days,
                         "convergence_rate_pct": 100 * t["converged"].mean(),
                         "days_to_converge_mean": c["days"].mean(), "days_to_converge_median": c["days"].median(),
                         "converged_within_20_days_pct": 100 * (t["converged"] & (t["days"] <= 20)).mean(),
                         "holding_days_mean_all": t["days"].mean(),
                         "profitable_trades_pct": 100 * (t["net"] > 0).mean(),
                         "net_converged_trade_pct": 100 * c["net"].mean(),
                         "net_failed_trade_pct": 100 * t.loc[~t["converged"], "net"].mean(),
                         "exit_converged_pct": 100 * (t["reason"] == "converged").mean(),
                         "exit_time_stop_pct": 100 * (t["reason"] == "stop").mean(),
                         "exit_window_end_pct": 100 * (t["reason"] == "end").mean(),
                         "exit_stock_stopped_trading_pct": 100 * (t["reason"] == "delist").mean()})
    return pd.DataFrame(rows)


def risk(monthly):
    """Table 7: drawdown, share of positive months and exposure to the S&P 500."""
    mkt = pd.read_parquet(pl.DATA_PATH, columns=["DlyCalDt", "sprtrn"]).groupby("DlyCalDt")["sprtrn"].first()
    mkt_m = (1 + mkt).groupby(mkt.index.to_period("M")).prod() - 1
    mkt_m.index = mkt_m.index.astype(str)
    import statsmodels.api as sm
    rows = []
    for period, label in SAMPLES.items():
        for spec in SPECS:
            g = monthly[(monthly["period"] == period) & (monthly["spec"] == spec)].set_index("month")["net"]
            wealth = (1 + g).cumprod()
            x = sm.add_constant(mkt_m.reindex(g.index).to_numpy())
            res = sm.OLS(g.to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": pl.NW_LAGS})
            rows.append({"sample": label, "strategy": NAMES[spec],
                         "max_drawdown_pct": 100 * (wealth / wealth.cummax() - 1).min(),
                         "positive_months_pct": 100 * (g > 0).mean(),
                         "market_beta": res.params[1], "market_beta_nw_t": res.tvalues[1],
                         "alpha_monthly_bp": 1e4 * res.params[0], "alpha_nw_t": res.tvalues[0]})
    return pd.DataFrame(rows)


def robustness(monthly):
    """Table 8: mean monthly net return in each robustness run."""
    runs = {"main": monthly}
    for path in sorted(glob.glob(os.path.join(RAW, "robustness", "*", "monthly_returns.csv"))):
        runs[os.path.basename(os.path.dirname(path))] = pd.read_csv(path)
    rows = []
    for run, m in runs.items():
        for period, label in SAMPLES.items():
            for spec in SPECS:
                g = m[(m["period"] == period) & (m["spec"] == spec)]["net"]
                mean, t, _ = nw(g)
                rows.append({"run": run, "sample": label, "strategy": NAMES[spec], "mean_monthly_net_bp": 1e4 * mean, "nw_t": t})
    return pd.DataFrame(rows)


IMPL_RUNS = {
    "Before costs": ("main", "gross"),
    "Base: 10 bp per leg each way, 0.5% borrow": ("main", "net"),
    "Doubled: 20 bp per leg each way, 1% borrow": ("cost20", "net"),
    "Quoted half-spreads, 0.5% borrow": ("quoted", "net"),
    "Next-day execution, base costs": ("nextday", "net"),
}


def implementation(monthly):
    """Table 10: mean monthly return of each strategy under different cost and timing assumptions."""
    rows = []
    for scenario, (run, col) in IMPL_RUNS.items():
        path = os.path.join(RAW, "robustness", run, "monthly_returns.csv")
        if run != "main" and not os.path.exists(path):
            continue
        m = monthly if run == "main" else pd.read_csv(path)
        for period, label in SAMPLES.items():
            row = {"scenario": scenario, "sample": label}
            for spec in SPECS:
                mean, t, _ = nw(m[(m["period"] == period) & (m["spec"] == spec)][col])
                row[f"{NAMES[spec]} bp"] = 1e4 * mean
                row[f"{NAMES[spec]} t"] = t
            rows.append(row)
    return pd.DataFrame(rows)


def stop_comparison(monthly, trades):
    """Table 9 (appendix): the same cointegration pairs with no stop, our time stop, or a spread stop."""
    path = os.path.join(RAW, "robustness", "spreadstop")
    if not os.path.exists(os.path.join(path, "trades.csv")):
        return pd.DataFrame()
    sm, st = pd.read_csv(os.path.join(path, "monthly_returns.csv")), pd.read_csv(os.path.join(path, "trades.csv"))
    variants = {
        "No stop": (monthly, trades, "coint"),
        f"Time stop ({pl.STOP_MULT:g} x half-life)": (monthly, trades, "coint_stop"),
        f"Spread stop ({pl.STOP_SD:g} SDs)": (sm, st, "coint_stop"),
    }
    cal = pd.read_parquet(pl.DATA_PATH, columns=["DlyCalDt"])["DlyCalDt"].drop_duplicates()
    month_days = cal.dt.to_period("M").value_counts()
    rows = []
    for period, label in SAMPLES.items():
        starts = pl.period_starts(period)
        slot_days = pl.N_PAIRS * sum(month_days.reindex(pd.period_range(p0, p0 + pl.TRADE_MONTHS - 1, freq="M")).sum() for p0 in starts)
        for name, (m, t, spec) in variants.items():
            g = m[(m["period"] == period) & (m["spec"] == spec)].set_index("month")["net"]
            tt = t[(t["period"] == period) & (t["spec"] == spec)]
            conv = tt["reason"] == "converged"
            wealth = (1 + g).cumprod()
            _, tstat, _ = nw(g)
            rows.append({"sample": label, "stop": name, "mean_monthly_net_bp": 1e4 * g.mean(), "nw_t": tstat,
                         "annual_vol_pct": 100 * np.sqrt(12) * g.std(), "sharpe_net": pl.sharpe(g),
                         "max_drawdown_pct": 100 * (wealth / wealth.cummax() - 1).min(),
                         "trades": len(tt), "convergence_rate_pct": 100 * conv.mean(),
                         "net_failed_trade_pct": 100 * tt.loc[~conv, "net"].mean(),
                         "closed_by_stop_pct": 100 * (tt["reason"] == "stop").mean(),
                         "holding_days_mean": tt["days"].mean(),
                         "time_in_market_pct": 100 * tt["days"].sum() / slot_days})
    return pd.DataFrame(rows)


CAPITAL = {
    "net": "Committed capital (all 20 pair slots, headline)",
    "net_employed": "Employed capital, monthly (pairs active that month, Rad et al. eq. 14)",
    "net_in_use": "Capital in use, daily (pairs with an open position that day)",
}


def capital_measures(monthly):
    """Table 11: the same net returns divided by three different capital bases."""
    rows = []
    for col, label in CAPITAL.items():
        for period, sample in SAMPLES.items():
            row = {"capital_base": label, "sample": sample}
            for spec in SPECS:
                g = monthly[(monthly["period"] == period) & (monthly["spec"] == spec)][col]
                mean, t, _ = nw(g)
                row[f"{NAMES[spec]} bp"] = 1e4 * mean
                row[f"{NAMES[spec]} t"] = t
                row[f"{NAMES[spec]} sharpe"] = pl.sharpe(g)
            rows.append(row)
    return pd.DataFrame(rows)


def text_block(title, note, df, index=None):
    shown = df.set_index(index) if index else df
    return f"{title}\n{note}\n\n{shown.to_string(float_format=lambda v: f'{v:.2f}')}"


def main():
    monthly, trades, cands, ctr = load()
    tables = {
        "1_core_results": (core_results(monthly), "Table 1. Monthly returns of the five strategies, and the hypothesis tests",
                           "bp = basis points a month on committed capital (20 pair slots). nw_t = Newey-West t-stat (6 lags). Test rows are the monthly difference in net return."),
        "2a_month_by_month": (month_by_month(monthly), "Table 2a. Net return every month (%)", "Full series; for the appendix."),
        "2b_year_by_year": (year_by_year(monthly), "Table 2b. Net return per calendar year (%)", "Monthly net returns compounded within each year."),
        "3_costs": (costs(monthly, trades), "Table 3. What costs take away",
                    "Per trade in %, per month in bp. Break-even = the cost per leg at open and at close (bp) at which the average trade's net return is zero; we assume " + f"{1e4 * pl.FIXED_COST:g}."),
        "4_filters": (filters(cands), "Table 4. What the pair-selection steps keep",
                      "Averages over portfolios. Pass rate = share of tested pairs with Engle-Granger p < 0.05."),
        "5_accepted_vs_rejected": (accepted_vs_rejected(cands, ctr), "Table 5. Do pairs that pass the cointegration test behave better?",
                                   "First 20 accepted vs first 20 rejected pairs in distance order, all traded with the distance rule and no stop. Difference and nw_t are per-portfolio differences (accepted minus rejected)."),
        "6_trade_stats": (trade_stats(trades, monthly), "Table 6. How the trades behave",
                          "Time in market = share of pair-slot days with an open position. Days are trading days."),
        "7_risk": (risk(monthly), "Table 7. Risk",
                   "Market = S&P 500 total return (CRSP sprtrn). Beta and alpha from a regression of monthly net return on the market, Newey-West t-stats."),
        "8_robustness": (robustness(monthly), "Table 8. Robustness runs",
                         "main = all screens as in the README; industry = pairs within one Fama-French 48 industry; nospac = SPACs removed; nosamecompany = no pairs of two share classes of one company; spreadstop = time stop replaced by a spread stop (only the Time stop and Combined rows change); cost20 = 20 bp per leg each way and 1% borrow; quoted = each leg pays its closing quoted half-spread; nextday = every trade one day after its signal."),
        "9_stop_comparison": (stop_comparison(monthly, trades), "Table 9 (appendix). Time stop vs a conventional spread stop",
                              f"Same cointegration pairs. Spread stop = close when the spread is more than k formation SDs from zero; k = {pl.STOP_SD:g} was the best of 3, 4, 5 and 6 on 2010-2018 (output/calibration.txt), chosen the same way as the time stop."),
        "10_implementation": (implementation(monthly), "Table 10. Implementation economics: returns under different costs and execution timing",
                              "Mean monthly return on committed capital, bp, with Newey-West t-stats. Base = the main run. Quoted = closing (ask - bid) / (ask + bid) for each leg on the day it trades. Next-day = open and close at the close one trading day after the signal."),
        "11_capital_measures": (capital_measures(monthly), "Table 11. Net returns on committed, employed (monthly, Rad et al.) and in-use capital",
                                "Same trades, three denominators. Committed = portfolio P&L / 20 pair slots (headline). Employed (monthly, Rad et al. eq. 14) = each month's P&L / the selected pairs with a position open or a cost paid that month. In use = each day's P&L / the pairs with a position open that day. bp a month, Newey-West t-stats, annualised Sharpe."),
    }
    os.makedirs(TABLES, exist_ok=True)
    for old in glob.glob(os.path.join(TABLES, "*.csv")):
        os.remove(old)
    blocks = ["Pairs trading results. Generated by tables.py from output/ (do not edit by hand).",
              f"Calibration footnote: the time stop ({pl.STOP_MULT:g}x half-life) was chosen on 2010-2018 from 1, 2, 3, 4 and 6x; no stop scored better than any of them (output/calibration.txt)."]
    for name, (df, title, note) in tables.items():
        df.to_csv(os.path.join(TABLES, f"{name}.csv"), index=False)
        blocks.append(text_block(title, note, df))
    with open(os.path.join(OUT, "tables.txt"), "w") as f:
        f.write("\n\n\n".join(blocks) + "\n")
    print("wrote", sorted(os.listdir(TABLES)))


if __name__ == "__main__":
    main()
