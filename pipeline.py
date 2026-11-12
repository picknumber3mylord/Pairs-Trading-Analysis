import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

DATA_PATH = "data/crsp_daily.parquet"
INDUSTRY_PATH = "data/industry.csv"
OUT_DIR = "results"

FORM_MONTHS = 12
TRADE_MONTHS = 6
N_STOCKS = 2000
N_CANDIDATES = 100
N_PAIRS = 20
ENTRY_SD = 2.0
COINT_P = 0.05
MAX_HALF_LIFE = 6.9
STOP_MULT = 3.0
FALLBACK_HALF_SPREAD = 0.001
MAX_HALF_SPREAD = 0.05
BORROW_FEE = 0.01
NW_LAGS = 6
PERIODS = {"dev": ("2010-01", "2018-07"), "oos": ("2019-01", "2023-07")}
SPECS = ["distance", "coint", "coint_hl", "coint_stop", "combined"]
COMPARISONS = [("coint", "distance"), ("coint_hl", "coint"), ("coint_stop", "coint"), ("combined", "coint")]
TRADE_COLUMNS = ["start", "rank", "stop", "entry_date", "exit_date", "entry", "exit", "days", "reason", "gross", "net"]


def settings_text():
    return "\n".join([
        "Settings",
        f"  formation months {FORM_MONTHS}, trading months {TRADE_MONTHS}, new portfolio every month",
        f"  universe: top {N_STOCKS} stocks by formation dollar volume with no missing formation returns",
        f"  candidates: {N_CANDIDATES} closest pairs by distance, same-PERMCO pairs excluded",
        f"  pairs per portfolio: {N_PAIRS}",
        f"  entry: normalized price gap above {ENTRY_SD} formation SDs; exit: gap crosses zero, time stop, delisting or window end",
        f"  cointegration: Engle-Granger p-value below {COINT_P} on log normalized prices",
        "  half-life: AR(1) fit of the daily change in the formation-period normalized price gap on its lagged level",
        f"  half-life filter: at most {MAX_HALF_LIFE} trading days",
        f"  time stop: {STOP_MULT} x half-life trading days, no re-entry until the gap crosses zero",
        f"  development windows start {PERIODS['dev'][0]} to {PERIODS['dev'][1]}, out-of-sample windows start {PERIODS['oos'][0]} to {PERIODS['oos'][1]}",
        f"  Newey-West lags {NW_LAGS}",
        "Cost model",
        "  transaction cost: quoted half-spread (ask - bid) / (ask + bid) on each leg at open and at close",
        f"  missing or invalid quote (bid <= 0, ask < bid, half-spread > {MAX_HALF_SPREAD}): {FALLBACK_HALF_SPREAD} per leg per side",
        f"  short borrow: {BORROW_FEE} per year on the short leg value, charged daily",
        "  sizing: $1 long and $1 short per pair at open",
        f"  return on committed capital: portfolio P&L divided by {N_PAIRS} pair slots",
        "  return on employed capital: portfolio P&L divided by the selected pairs that opened at least one trade in the window (Gatev et al.)",
        "  return on capital in use: daily portfolio P&L divided by the pairs with an open position or a cost that day",
    ])


def load_panel(df):
    df["DlyCalDt"] = pd.to_datetime(df["DlyCalDt"])
    hs = (df["DlyAsk"] - df["DlyBid"]) / (df["DlyAsk"] + df["DlyBid"])
    ok = (df["DlyBid"] > 0) & (df["DlyAsk"] >= df["DlyBid"]) & (hs <= MAX_HALF_SPREAD)
    df["hs"] = hs.where(ok)
    df["dv"] = df["DlyPrc"].abs() * df["DlyVol"]
    s = df.set_index(["DlyCalDt", "PERMNO"])
    ret = s["DlyRet"].unstack()
    dates, permnos = ret.index, ret.columns
    dv = s["dv"].unstack().reindex(index=dates, columns=permnos)
    hs = s["hs"].unstack().reindex(index=dates, columns=permnos)
    permco = df.groupby("PERMNO")["PERMCO"].last().reindex(permnos)
    return ret.to_numpy(), dv.to_numpy(), hs.to_numpy(), permco.to_numpy(), dates, permnos.to_numpy()


def load_data():
    df = pd.read_parquet(DATA_PATH, columns=["PERMNO", "PERMCO", "DlyCalDt", "DlyPrc", "DlyRet", "DlyVol", "DlyBid", "DlyAsk"])
    return load_panel(df)


def window_dates(dates, start):
    month = dates.to_period("M")
    form = np.flatnonzero((month >= start - FORM_MONTHS) & (month < start))
    trade = np.flatnonzero((month >= start) & (month < start + TRADE_MONTHS))
    return form, trade


def form_pairs(Rf, DVf, permco, permnos, n_stocks, industry=None):
    valid = ~np.isnan(Rf).any(0)
    liq = np.where(valid, np.nansum(DVf, 0), -1.0)
    stocks = np.argsort(-liq)[:min(n_stocks, int(valid.sum()))]
    P = np.cumprod(1 + Rf[:, stocks], 0)
    sq = (P ** 2).sum(0)
    D = sq[:, None] + sq[None, :] - 2 * P.T @ P
    iu, ju = np.triu_indices(len(stocks), 1)
    dist = D[iu, ju]
    pc = permco[stocks]
    dist[pc[iu] == pc[ju]] = np.inf
    if industry is not None:
        ind = industry[stocks]
        dist[~(ind[iu] == ind[ju])] = np.inf
    rows = []
    for rank, k in enumerate(np.argsort(dist)[:N_CANDIDATES]):
        pa, pb = P[:, iu[k]], P[:, ju[k]]
        x, y = np.log(pa), np.log(pb)
        gap = pa - pb
        phi = np.polyfit(gap[:-1], np.diff(gap), 1)[0]
        rows.append({
            "rank": rank,
            "a": stocks[iu[k]],
            "b": stocks[ju[k]],
            "permno_a": permnos[stocks[iu[k]]],
            "permno_b": permnos[stocks[ju[k]]],
            "dist": dist[k],
            "pval": coint(x, y)[1],
            "half_life": -np.log(2) / np.log(1 + phi) if -1 < phi < 0 else np.inf,
            "sigma": np.std(pa - pb, ddof=1),
        })
    return pd.DataFrame(rows), len(stocks)


def half_spread(x):
    return FALLBACK_HALF_SPREAD if x != x else x


def simulate(ra, rb, ha, hb, sigma, stop_days):
    ra, rb, ha, hb = ra.tolist(), rb.tolist(), ha.tolist(), hb.tolist()
    T = len(ra)
    net, gross, held = np.zeros(T), np.zeros(T), np.zeros(T)
    trades = []
    pa = pb = 1.0
    side = blocked = entry = 0
    vl = vs = tg = tn = 0.0
    for t in range(T):
        dead = ra[t] != ra[t] or rb[t] != rb[t]
        xa = 0.0 if ra[t] != ra[t] else ra[t]
        xb = 0.0 if rb[t] != rb[t] else rb[t]
        pa *= 1 + xa
        pb *= 1 + xb
        d = pa - pb
        if side:
            rl, rs = (xb, xa) if side > 0 else (xa, xb)
            g = vl * rl - vs * rs
            fee = BORROW_FEE / 252 * vs
            gross[t] = g
            net[t] = g - fee
            held[t] = 1
            tg += g
            tn += g - fee
            vl *= 1 + rl
            vs *= 1 + rs
            if dead:
                reason = "delist"
            elif d * side <= 0:
                reason = "converged"
            elif stop_days is not None and t - entry >= stop_days:
                reason = "stop"
            elif t == T - 1:
                reason = "end"
            else:
                reason = None
            if reason:
                cl, cs = (hb[t], ha[t]) if side > 0 else (ha[t], hb[t])
                cost = vl * half_spread(cl) + vs * half_spread(cs)
                net[t] -= cost
                tn -= cost
                trades.append({"entry": entry, "exit": t, "days": t - entry, "reason": reason, "gross": tg, "net": tn})
                if reason == "stop":
                    blocked = side
                side = 0
        if dead:
            break
        if blocked and d * blocked <= 0:
            blocked = 0
        if not side and not blocked and t < T - 1 and abs(d) > ENTRY_SD * sigma:
            side = 1 if d > 0 else -1
            entry = t
            vl = vs = 1.0
            cost = half_spread(ha[t]) + half_spread(hb[t])
            net[t] -= cost
            tg, tn = 0.0, -cost
    return net, gross, held, trades


def form_window(R, DV, HS, PC, dates, permnos, start, n_stocks, industry=None):
    fi, ti = window_dates(dates, start)
    cand, universe = form_pairs(R[fi], DV[fi], PC, permnos, n_stocks, industry)
    cols = np.union1d(cand["a"], cand["b"])
    return {"start": start, "dates": dates[ti], "universe": universe, "cand": cand, "cols": cols, "Rt": R[np.ix_(ti, cols)], "Ht": HS[np.ix_(ti, cols)]}


def trade_window(w, stop_mult):
    out, rows = [], []
    for c in w["cand"].itertuples():
        i, j = np.searchsorted(w["cols"], [c.a, c.b])
        stop_days = int(np.ceil(stop_mult * c.half_life)) if stop_mult and np.isfinite(c.half_life) else None
        net, gross, held, trades = simulate(w["Rt"][:, i], w["Rt"][:, j], w["Ht"][:, i], w["Ht"][:, j], c.sigma, stop_days)
        out.append((net, gross, held))
        rows += [{"start": str(w["start"]), "rank": c.rank, "stop": stop_mult is not None, "entry_date": w["dates"][x["entry"]], "exit_date": w["dates"][x["exit"]], **x} for x in trades]
    return tuple(np.array(v) for v in zip(*out)), pd.DataFrame(rows, columns=TRADE_COLUMNS)


def run_window(R, DV, HS, PC, dates, permnos, start, n_stocks, industry=None):
    w = form_window(R, DV, HS, PC, dates, permnos, start, n_stocks, industry)
    plain, plain_trades = trade_window(w, None)
    stopped, stopped_trades = trade_window(w, STOP_MULT)
    w["sims"] = {False: plain, True: stopped}
    w["trades"] = pd.concat([plain_trades, stopped_trades], ignore_index=True)
    return w


def period_starts(period):
    a, b = PERIODS[period]
    return pd.period_range(a, b, freq="M")


def portfolio(idx, sims):
    return tuple(x[idx].sum(0) / N_PAIRS for x in sims)


def to_monthly(dates, net, gross):
    return pd.DataFrame({"net": net, "gross": gross}).add(1).groupby(dates.to_period("M")).prod().sub(1)


def select(cand, max_half_life=MAX_HALF_LIFE):
    coint_ok = (cand["pval"] < COINT_P).to_numpy()
    fast = coint_ok & (cand["half_life"] <= max_half_life).to_numpy()
    first = np.arange(min(N_PAIRS, len(cand)))
    return {
        "distance": (first, False),
        "coint": (np.flatnonzero(coint_ok)[:N_PAIRS], False),
        "coint_hl": (np.flatnonzero(fast)[:N_PAIRS], False),
        "coint_stop": (np.flatnonzero(coint_ok)[:N_PAIRS], True),
        "combined": (np.flatnonzero(fast)[:N_PAIRS], True),
    }


def build_tables(windows):
    cands, monthly, wspec, trades, pairs, ctrades = [], [], [], [], [], []
    for w in windows:
        cand, tag = w["cand"], {"period": w["period"], "start": str(w["start"])}
        accepted = (cand["pval"] < COINT_P).to_numpy()
        cands.append(cand.drop(columns=["a", "b"]).assign(**tag, universe=w["universe"], accepted=accepted))
        for spec, (idx, stop) in select(cand).items():
            net, gross, held = portfolio(idx, w["sims"][stop])
            pn, pg, ph = (x[idx] for x in w["sims"][stop])
            traded = max(int((ph.sum(1) > 0).sum()), 1)
            engaged = np.maximum(((ph > 0) | (pn != 0)).sum(0), 1)
            m = to_monthly(w["dates"], net, gross)
            m = m.join(to_monthly(w["dates"], pn.sum(0) / traded, pg.sum(0) / traded).add_suffix("_employed"))
            m = m.join(to_monthly(w["dates"], pn.sum(0) / engaged, pg.sum(0) / engaged).add_suffix("_in_use"))
            monthly.append(m.rename_axis("month").reset_index().assign(**tag, spec=spec))
            wspec.append({**tag, "spec": spec, "pairs": len(idx), "deployed": held.mean(), "window_net": np.prod(1 + net) - 1, "window_gross": np.prod(1 + gross) - 1})
            t = w["trades"]
            trades.append(t[t["stop"].eq(stop) & t["rank"].isin(idx)].assign(**tag, spec=spec))
        t = w["trades"][w["trades"]["stop"].eq(False)]
        ctrades.append(t.assign(**tag, accepted=accepted[t["rank"].to_numpy(dtype=int)]))
        n = t.groupby("rank").size().reindex(cand["rank"], fill_value=0).to_numpy()
        c = t[t["reason"] == "converged"].groupby("rank").size().reindex(cand["rank"], fill_value=0).to_numpy()
        pairs.append(pd.DataFrame({**tag, "rank": cand["rank"].to_numpy(), "accepted": accepted, "trades": n, "converged": c, "net_total": w["sims"][False][0].sum(1)}))
    cands = pd.concat(cands, ignore_index=True)
    ids = cands[["start", "rank", "permno_a", "permno_b"]]
    monthly = pd.concat(monthly, ignore_index=True)
    values = ["net", "gross", "net_employed", "gross_employed", "net_in_use", "gross_in_use"]
    strat = monthly.groupby(["period", "spec", "month"])[values].mean().reset_index()
    strat["portfolios"] = monthly.groupby(["period", "spec", "month"]).size().to_numpy()
    return {
        "candidates": cands,
        "monthly_returns": strat,
        "window_specs": pd.DataFrame(wspec),
        "trades": pd.concat(trades, ignore_index=True).merge(ids, on=["start", "rank"]),
        "candidate_trades": pd.concat(ctrades, ignore_index=True).merge(ids, on=["start", "rank"]),
        "pair_outcomes": pd.concat(pairs, ignore_index=True),
    }


def nw_test(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    res = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    return res.params[0], res.tvalues[0], res.pvalues[0]


def sharpe(x):
    return np.sqrt(12) * x.mean() / x.std()


def trade_stats(t):
    conv = t["reason"] == "converged"
    return {
        "trades": len(t),
        "convergence_rate": conv.mean(),
        "mean_holding_days": t["days"].mean(),
        "mean_net_per_trade": t["net"].mean(),
        "mean_gross_per_trade": t["gross"].mean(),
        "mean_net_converged": t.loc[conv, "net"].mean(),
        "mean_net_failed": t.loc[~conv, "net"].mean(),
        "share_stop_exits": (t["reason"] == "stop").mean(),
        "share_end_exits": (t["reason"] == "end").mean(),
        "share_delist_exits": (t["reason"] == "delist").mean(),
    }


def selection_summary(cands):
    fast = cands["accepted"] & (cands["half_life"] <= MAX_HALF_LIFE)
    per_window = cands.assign(fast=fast).groupby(["period", "start"]).agg(
        universe=("universe", "first"),
        candidates=("rank", "size"),
        cointegrated=("accepted", "sum"),
        cointegrated_and_fast=("fast", "sum"),
    )
    return per_window.groupby("period").agg(["mean", "min", "max"]).pipe(lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()


def spec_summary(strat, wspec, trades):
    rows = []
    for period in strat["period"].unique():
        for spec in SPECS:
            g = strat[(strat["period"] == period) & (strat["spec"] == spec)].sort_values("month")
            ws = wspec[(wspec["period"] == period) & (wspec["spec"] == spec)]
            t = trades[(trades["period"] == period) & (trades["spec"] == spec)]
            _, tstat, p = nw_test(g["net"])
            rows.append({
                "period": period,
                "spec": spec,
                "months": len(g),
                "mean_monthly_net": g["net"].mean(),
                "mean_monthly_gross": g["gross"].mean(),
                "ann_return_net": 12 * g["net"].mean(),
                "ann_vol_net": np.sqrt(12) * g["net"].std(),
                "sharpe_net": sharpe(g["net"]),
                "sharpe_gross": sharpe(g["gross"]),
                "mean_monthly_net_employed": g["net_employed"].mean(),
                "sharpe_net_employed": sharpe(g["net_employed"]),
                "mean_monthly_net_in_use": g["net_in_use"].mean(),
                "sharpe_net_in_use": sharpe(g["net_in_use"]),
                "nw_t_mean_net": tstat,
                "nw_p_mean_net": p,
                "windows": len(ws),
                "avg_pairs_selected": ws["pairs"].mean(),
                "avg_capital_deployed": ws["deployed"].mean(),
                "avg_window_return_net": ws["window_net"].mean(),
                "avg_window_return_gross": ws["window_gross"].mean(),
                "trades_per_pair": len(t) / ws["pairs"].sum(),
                **trade_stats(t),
            })
    return pd.DataFrame(rows)


def spec_tests(strat):
    rows = []
    for period in strat["period"].unique():
        piv = strat[strat["period"] == period].pivot(index="month", columns="spec", values="net")
        for a, b in COMPARISONS:
            mean, tstat, p = nw_test(piv[a] - piv[b])
            rows.append({"period": period, "comparison": f"{a} - {b}", "mean_monthly_diff": mean, "nw_t": tstat, "nw_p": p, "sharpe_a": sharpe(piv[a]), "sharpe_b": sharpe(piv[b])})
    return pd.DataFrame(rows)


def acc_rej_summary(pairs, ctrades):
    rows = []
    for period in pairs["period"].unique():
        for accepted in (True, False):
            p = pairs[(pairs["period"] == period) & (pairs["accepted"] == accepted)]
            t = ctrades[(ctrades["period"] == period) & (ctrades["accepted"] == accepted)]
            rows.append({
                "period": period,
                "group": "accepted" if accepted else "rejected",
                "pairs": len(p),
                "share_pairs_traded": (p["trades"] > 0).mean(),
                "mean_net_per_pair": p["net_total"].mean(),
                **trade_stats(t),
            })
    return pd.DataFrame(rows)


def acc_rej_tests(pairs, ctrades):
    rows = []
    for period in pairs["period"].unique():
        p = pairs[pairs["period"] == period]
        t = ctrades[ctrades["period"] == period].assign(conv=lambda d: d["reason"].eq("converged"))
        measures = {
            "convergence_rate": t.groupby(["start", "accepted"])["conv"].mean().unstack(),
            "mean_net_per_trade": t.groupby(["start", "accepted"])["net"].mean().unstack(),
            "mean_net_per_pair": p.groupby(["start", "accepted"])["net_total"].mean().unstack(),
        }
        for name, tab in measures.items():
            diff = (tab[True] - tab[False]).sort_index().dropna()
            mean, tstat, pv = nw_test(diff)
            rows.append({"period": period, "measure": name, "windows": len(diff), "mean_diff_accepted_minus_rejected": mean, "nw_t": tstat, "nw_p": pv})
    return pd.DataFrame(rows)


def fmt(t):
    return t.to_string(float_format=lambda v: f"{v:.4f}")


def load_industry(permnos):
    ind = pd.read_csv(INDUSTRY_PATH).set_index("PERMNO")["ff48"]
    return ind.reindex(permnos).to_numpy(dtype=float)


def main():
    by_industry = "industry" in sys.argv[1:]
    out_dir = os.path.join(OUT_DIR, "industry") if by_industry else OUT_DIR
    R, DV, HS, PC, dates, permnos = load_data()
    industry = load_industry(permnos) if by_industry else None
    windows = []
    for period in PERIODS:
        for start in period_starts(period):
            w = run_window(R, DV, HS, PC, dates, permnos, start, N_STOCKS, industry)
            del w["Rt"], w["Ht"]
            w["period"] = period
            windows.append(w)
            print(start, period, w["universe"], int((w["cand"]["pval"] < COINT_P).sum()), flush=True)

    tables = build_tables(windows)
    summaries = {
        "selection_summary": selection_summary(tables["candidates"]),
        "spec_summary": spec_summary(tables["monthly_returns"], tables["window_specs"], tables["trades"]),
        "spec_tests": spec_tests(tables["monthly_returns"]),
        "accepted_vs_rejected": acc_rej_summary(tables["pair_outcomes"], tables["candidate_trades"]),
        "accepted_vs_rejected_tests": acc_rej_tests(tables["pair_outcomes"], tables["candidate_trades"]),
    }
    os.makedirs(out_dir, exist_ok=True)
    for name, t in {**tables, **summaries}.items():
        t.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    parts = [settings_text()]
    if by_industry:
        parts[0] += "\nRobustness extension, added after the frozen primary run\n  candidates restricted to pairs in the same Fama-French 48 industry (current SEC SIC codes); unmatched stocks cannot form pairs"
    for name, t in summaries.items():
        shown = t.set_index(["period", "spec"]).astype(float).T if name == "spec_summary" else t.set_index("period")
        parts.append(f"{name}\n\n{fmt(shown)}")
    text = "\n\n\n".join(parts) + "\n"
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
