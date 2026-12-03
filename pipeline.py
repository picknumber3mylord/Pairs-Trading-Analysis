import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial.distance import pdist
from statsmodels.tsa.stattools import coint

DATA_PATH = "data/crsp_daily.parquet"
INDUSTRY_PATH = "data/industry.csv"
NAMES_PATH = "data/name_spells.csv"
OUT_DIR = "output"

FORM_MONTHS = 12
TRADE_MONTHS = 6
N_STOCKS = 3000
N_CANDIDATES = 1500
N_PAIRS = 20
N_COMPARE = 20
ENTRY_SD = 2.0
COINT_P = 0.05
HALF_LIFE_RANGE = (2.0, 30.0)
STOP_MULT = 4.0
STOP_SD = 6.0
MIN_PRICE = 1.0
SIZE_CUTOFF = 0.10
FIXED_COST = 0.001
BORROW_FEE = 0.005
NW_LAGS = 6
NEXT_DAY = False  # robustness: act on each signal at the next day's close
PERIODS = {"dev": ("2010-01", "2018-07"), "oos": ("2019-01", "2023-07")}
SPECS = ["distance", "coint", "coint_hl", "coint_stop", "combined"]
COMPARISONS = [("coint", "distance"), ("coint_hl", "coint"), ("coint_stop", "coint"), ("combined", "coint")]
SPAC_PATTERN = r"ACQUISITION|\bACQ\b|MERGER CORP|BLANK CHECK"
NEAR_TEN = (9.5, 10.6)
NEAR_TEN_SHARE = 0.9
TRADE_COLUMNS = ["start", "rank", "rule", "stop", "entry_date", "exit_date", "entry", "exit", "days", "reason", "gross", "net"]


def settings_text():
    return "\n".join([
        "Settings",
        f"  formation months {FORM_MONTHS}, trading months {TRADE_MONTHS}, new portfolio every month",
        f"  screens (formation data only): price at least ${MIN_PRICE:.0f} on every day, not in the bottom {SIZE_CUTOFF:.0%} by market cap on the last formation day, a return and positive volume on every day",
        f"  universe: top {N_STOCKS} screened stocks by formation dollar volume",
        "  prices: total-return index, $1 at the start of formation; distance trading restarts it at $1 when trading begins",
        "  distance: sum of squared differences of normalized prices; pairs of two share classes are allowed",
        f"  pairs per portfolio: {N_PAIRS}",
        f"  cointegration: Engle-Granger p-value below {COINT_P} (stock a on stock b, normalized price levels, a = lower PERMNO), walking down the distance ranking until {N_PAIRS} pass, at most {N_CANDIDATES} candidates",
        "  distance trading: gap pa - pb, open above 2 formation SDs of the gap, $1 long and $1 short",
        "  cointegration trading: spread pa - (alpha + beta pb) with formation OLS alpha, beta and prices continuing from formation; open above 2 formation SDs of the spread, $1 in a and $beta in b on opposite sides",
        "  exit: spread crosses zero, time stop, last available day of either stock, or window end; pairs can re-open",
        f"  half-life: AR(1) fit of the daily change in the formation cointegration spread on its lagged level; filter between {HALF_LIFE_RANGE[0]:g} and {HALF_LIFE_RANGE[1]:g} trading days",
        f"  time stop: {STOP_MULT:g} x half-life trading days, no re-entry until the spread crosses zero",
        "  missing return inside a stock's trading window: treated as 0",
        f"  accepted vs rejected: the first {N_COMPARE} accepted and first {N_COMPARE} rejected pairs in distance order, all traded with the distance rule and no stop",
        f"  development windows start {PERIODS['dev'][0]} to {PERIODS['dev'][1]}, out-of-sample windows start {PERIODS['oos'][0]} to {PERIODS['oos'][1]}",
        f"  Newey-West lags {NW_LAGS}",
        "Cost model",
        f"  transaction cost: fixed {FIXED_COST * 1e4:g} bp of each leg's opening value, at open and again at close",
        f"  short borrow: {BORROW_FEE:.1%} a year on the short leg's opening value, by calendar day",
        f"  return on committed capital: portfolio P&L divided by {N_PAIRS} pair slots",
        "  return on employed capital: each month's portfolio P&L divided by the selected pairs that had a position open (or paid a cost) during that month (Rad et al., eq. 14)",
        "  return on capital in use: daily portfolio P&L divided by the pairs with an open position or a cost that day",
    ])


def load_panel(df):
    df["DlyCalDt"] = pd.to_datetime(df["DlyCalDt"])
    df["prc"] = df["DlyPrc"].abs()
    df["dv"] = df["prc"] * df["DlyVol"]
    df["mcap"] = df["prc"] * df["ShrOut"] * 1000
    if "DlyBid" in df:  # quoted half-spread at the close, as a share of the midpoint
        ok = (df["DlyBid"] > 0) & (df["DlyAsk"] >= df["DlyBid"])
        df["hs"] = ((df["DlyAsk"] - df["DlyBid"]) / (df["DlyAsk"] + df["DlyBid"])).where(ok)
    s = df.set_index(["DlyCalDt", "PERMNO"])
    ret = s["DlyRet"].unstack()
    dates, permnos = ret.index, ret.columns

    def wide(col, dtype=float):
        return s[col].unstack().reindex(index=dates, columns=permnos).to_numpy(dtype=dtype)

    return {
        "R": ret.to_numpy(),
        "DV": wide("dv"),
        "PRC": wide("prc"),
        "MC": wide("mcap"),
        "PC": df.groupby("PERMNO")["PERMCO"].last().reindex(permnos).to_numpy(),
        "dates": dates,
        "permnos": permnos.to_numpy(),
        **({"HS": wide("hs")} if "hs" in df else {}),
    }


def load_data(quotes=False):
    cols = ["PERMNO", "PERMCO", "DlyCalDt", "DlyPrc", "DlyRet", "DlyVol", "ShrOut"] + (["DlyBid", "DlyAsk"] if quotes else [])
    df = pd.read_parquet(DATA_PATH, columns=cols)
    return load_panel(df)


def window_dates(dates, start):
    month = dates.to_period("M")
    form = np.flatnonzero((month >= start - FORM_MONTHS) & (month < start))
    trade = np.flatnonzero((month >= start) & (month < start + TRADE_MONTHS))
    return form, trade


def screen(Rf, DVf, Pf, mc_last):
    """Rad, Low and Faff (2016) screens, using formation data only."""
    traded = ~np.isnan(Rf).any(0) & (np.nan_to_num(DVf) > 0).all(0)
    priced = (np.nan_to_num(Pf, nan=np.inf) >= MIN_PRICE).all(0)
    has_mc = mc_last > 0
    big = has_mc & (mc_last > np.quantile(mc_last[has_mc], SIZE_CUTOFF))
    return traded & priced & big


def half_life(e):
    phi = np.polyfit(e[:-1], np.diff(e), 1)[0]
    return -np.log(2) / np.log(1 + phi) if -1 < phi < 0 else np.inf


def pair_stats(pa, pb):
    """Cointegration test and spread of stock a on stock b, both normalized prices."""
    beta, alpha = np.polyfit(pb, pa, 1)
    e = pa - (alpha + beta * pb)
    return {
        "pval": coint(pa, pb, trend="c", autolag="aic")[1],
        "alpha": alpha,
        "beta": beta,
        "resid_sd": np.std(e, ddof=1),
        "half_life": half_life(e),
        "gap_sd": np.std(pa - pb, ddof=1),
        "level_a": pa[-1],
        "level_b": pb[-1],
    }


def form_pairs(Rf, DVf, permco, permnos, n_stocks, industry=None, valid=None):
    if valid is None:
        valid = ~np.isnan(Rf).any(0)
    liq = np.where(valid, np.nansum(DVf, 0), -1.0)
    stocks = np.sort(np.argsort(-liq, kind="stable")[:min(n_stocks, int(valid.sum()))])
    P = np.cumprod(1 + Rf[:, stocks], 0)
    dist = pdist(P.T, "sqeuclidean")
    iu, ju = np.triu_indices(len(stocks), 1)
    if permco is not None:
        pc = permco[stocks]
        dist[pc[iu] == pc[ju]] = np.inf
    if industry is not None:
        ind = industry[stocks]
        dist[~(ind[iu] == ind[ju])] = np.inf
    rows, n_coint, n_fast, n_rej = [], 0, 0, 0
    for rank, k in enumerate(np.argsort(dist, kind="stable")[:N_CANDIDATES]):
        if not np.isfinite(dist[k]) or (n_coint >= max(N_PAIRS, N_COMPARE) and n_fast >= N_PAIRS and n_rej >= N_COMPARE):
            break
        s = pair_stats(P[:, iu[k]], P[:, ju[k]])
        n_coint += s["pval"] < COINT_P
        n_rej += not s["pval"] < COINT_P
        n_fast += s["pval"] < COINT_P and HALF_LIFE_RANGE[0] <= s["half_life"] <= HALF_LIFE_RANGE[1]
        rows.append({"rank": rank, "a": stocks[iu[k]], "b": stocks[ju[k]], "permno_a": permnos[stocks[iu[k]]], "permno_b": permnos[stocks[ju[k]]], "dist": dist[k], **s})
    return pd.DataFrame(rows), len(stocks)


def simulate(ra, rb, level_a, level_b, alpha, beta, sigma, cal, stop_days, stop_sd=None, ha=None, hb=None):
    """Trade one pair on the spread a - (alpha + beta * b): $1 in a and $beta in b, opposite sides.
    ha, hb: optional daily quoted half-spreads used as costs instead of FIXED_COST (robustness).
    NEXT_DAY: every decision uses the previous close's spread, so trades happen one day after the signal (robustness)."""
    va_ok, vb_ok = ~np.isnan(ra), ~np.isnan(rb)
    last = min(np.flatnonzero(va_ok)[-1] if va_ok.any() else -1, np.flatnonzero(vb_ok)[-1] if vb_ok.any() else -1)
    ra, rb = np.nan_to_num(ra), np.nan_to_num(rb)
    spread = (level_a * np.cumprod(1 + ra) - (alpha + beta * (level_b * np.cumprod(1 + rb)))).tolist()
    if NEXT_DAY:
        spread = [level_a - (alpha + beta * level_b)] + spread[:-1]
    ra, rb, cal = ra.tolist(), rb.tolist(), cal.tolist()
    if ha is not None:
        ha = [x if x == x else FIXED_COST for x in ha.tolist()]
        hb = [x if x == x else FIXED_COST for x in hb.tolist()]

    def leg_cost(t, size_a, size_b):
        if ha is None:
            return FIXED_COST * (size_a + size_b)
        return ha[t] * size_a + hb[t] * size_b

    T = len(ra)
    net, gross, held = np.zeros(T), np.zeros(T), np.zeros(T)
    trades = []
    side = blocked = entry = 0
    va = vb = size_a = size_b = short = tg = tn = 0.0
    for t in range(last + 1):
        s = spread[t]
        if side:
            g = va * ra[t] + vb * rb[t]
            fee = BORROW_FEE / 365 * cal[t] * short
            gross[t] = g
            net[t] = g - fee
            held[t] = 1
            tg += g
            tn += g - fee
            va *= 1 + ra[t]
            vb *= 1 + rb[t]
            if s * side <= 0:
                reason = "converged"
            elif (stop_days is not None and t - entry >= stop_days) or (stop_sd is not None and abs(s) > stop_sd * sigma):
                reason = "stop"
            elif t == T - 1:
                reason = "end"
            elif t == last:
                reason = "delist"
            else:
                reason = None
            if reason:
                cost = leg_cost(t, size_a, size_b)
                net[t] -= cost
                tn -= cost
                trades.append({"entry": entry, "exit": t, "days": t - entry, "reason": reason, "gross": tg, "net": tn})
                if reason == "stop":
                    blocked = side
                side = 0
        if blocked and s * blocked <= 0:
            blocked = 0
        if not side and not blocked and t < last and abs(s) > ENTRY_SD * sigma and (stop_sd is None or abs(s) <= stop_sd * sigma):
            side = 1 if s > 0 else -1
            entry = t
            va, vb = -side * 1.0, side * beta
            size_a, size_b = abs(va), abs(vb)
            short = -min(va, 0.0) - min(vb, 0.0)
            cost = leg_cost(t, size_a, size_b)
            net[t] -= cost
            tg, tn = 0.0, -cost
    return net, gross, held, trades


def form_window(D, start, n_stocks, industry=None, spac=None, permco=None):
    R, dates = D["R"], D["dates"]
    fi, ti = window_dates(dates, start)
    valid = screen(R[fi], D["DV"][fi], D["PRC"][fi], D["MC"][fi[-1]])
    screened = int(valid.sum())
    if spac is not None:
        named, near = spac
        valid &= ~(named[fi].any(0) | (near[fi].mean(0) >= NEAR_TEN_SHARE))
    cand, universe = form_pairs(R[fi], D["DV"][fi], permco, D["permnos"], n_stocks, industry, valid)
    cols = np.union1d(cand["a"], cand["b"])
    cal = np.diff(dates[np.r_[fi[-1], ti]].values).astype("timedelta64[D]").astype(float)
    w = {"start": start, "dates": dates[ti], "screened": screened, "universe": universe, "cand": cand, "cols": cols, "Rt": R[np.ix_(ti, cols)], "cal": cal}
    if "HS" in D:
        w["Ht"] = D["HS"][np.ix_(ti, cols)]
    return w


def trade_pairs(w, ranks, rule, stop_mult, stop_sd=None):
    """rule 'gap': plain price gap, prices restart at 1, $1 each side. rule 'coint': cointegration spread."""
    sims, rows = {}, []
    cand = w["cand"].set_index("rank")
    for r in ranks:
        c = cand.loc[r]
        i, j = np.searchsorted(w["cols"], [c["a"], c["b"]])
        if rule == "gap":
            args = (1.0, 1.0, 0.0, 1.0, c["gap_sd"])
        else:
            args = (c["level_a"], c["level_b"], c["alpha"], c["beta"], c["resid_sd"])
        stop_days = int(np.ceil(stop_mult * c["half_life"])) if stop_mult and np.isfinite(c["half_life"]) else None
        hs = (w["Ht"][:, i], w["Ht"][:, j]) if "Ht" in w else (None, None)
        net, gross, held, trades = simulate(w["Rt"][:, i], w["Rt"][:, j], *args, w["cal"], stop_days, stop_sd, *hs)
        sims[r] = (net, gross, held)
        rows += [{"start": str(w["start"]), "rank": r, "rule": rule, "stop": stop_mult is not None or stop_sd is not None, "entry_date": w["dates"][x["entry"]], "exit_date": w["dates"][x["exit"]], **x} for x in trades]
    return sims, pd.DataFrame(rows, columns=TRADE_COLUMNS)


def run_window(D, start, n_stocks, industry=None, spac=None, permco=None, spread_stop=False):
    w = form_window(D, start, n_stocks, industry, spac, permco)
    sel = select(w["cand"])
    gap_ranks = np.union1d(sel["distance"][0], compare_ranks(w["cand"]))
    coint_ranks = np.union1d(sel["coint"][0], sel["coint_hl"][0])
    w["sims"], tr = {}, []
    for key, ranks, mult in [(("gap", False), gap_ranks, None), (("coint", False), coint_ranks, None), (("coint", True), coint_ranks, STOP_MULT)]:
        if key == ("coint", True) and spread_stop:
            w["sims"][key], t = trade_pairs(w, ranks, "coint", None, STOP_SD)
        else:
            w["sims"][key], t = trade_pairs(w, ranks, key[0], mult)
        tr.append(t)
    w["trades"] = pd.concat(tr, ignore_index=True)
    return w


def compare_ranks(cand):
    """First N_COMPARE accepted and first N_COMPARE rejected pairs, in distance order."""
    ok = (cand["pval"] < COINT_P).to_numpy()
    ranks = cand["rank"].to_numpy()
    return np.sort(np.r_[ranks[ok][:N_COMPARE], ranks[~ok][:N_COMPARE]])


def period_starts(period):
    a, b = PERIODS[period]
    return pd.period_range(a, b, freq="M")


def portfolio(ranks, sims, T):
    out = [np.zeros(T), np.zeros(T), np.zeros(T)]
    for r in ranks:
        for k in range(3):
            out[k] += sims[r][k]
    return tuple(x / N_PAIRS for x in out)


def to_monthly(dates, net, gross):
    return pd.DataFrame({"net": net, "gross": gross}).add(1).groupby(dates.to_period("M")).prod().sub(1)


def in_range(half_life, lo_hi=HALF_LIFE_RANGE):
    return half_life.between(*lo_hi).to_numpy()


def select(cand):
    """Ranks traded by each strategy, its trading rule and whether the time stop applies."""
    ranks = cand["rank"].to_numpy()
    coint_ok = (cand["pval"] < COINT_P).to_numpy()
    fast = coint_ok & in_range(cand["half_life"])
    return {
        "distance": (ranks[:N_PAIRS], ("gap", False)),
        "coint": (ranks[coint_ok][:N_PAIRS], ("coint", False)),
        "coint_hl": (ranks[fast][:N_PAIRS], ("coint", False)),
        "coint_stop": (ranks[coint_ok][:N_PAIRS], ("coint", True)),
        "combined": (ranks[fast][:N_PAIRS], ("coint", True)),
    }


def build_tables(windows):
    cands, monthly, wspec, trades, pairs, ctrades = [], [], [], [], [], []
    for w in windows:
        cand, tag, T = w["cand"], {"period": w["period"], "start": str(w["start"])}, len(w["dates"])
        accepted = (cand["pval"] < COINT_P).to_numpy()
        cands.append(cand.drop(columns=["a", "b"]).assign(**tag, screened=w["screened"], universe=w["universe"], accepted=accepted))
        for spec, (ranks, key) in select(cand).items():
            sims = w["sims"][key]
            net, gross, held = portfolio(ranks, sims, T)
            pn = np.array([sims[r][0] for r in ranks]).reshape(len(ranks), T)
            pg = np.array([sims[r][1] for r in ranks]).reshape(len(ranks), T)
            ph = np.array([sims[r][2] for r in ranks]).reshape(len(ranks), T)
            active = (ph > 0) | (pn != 0)
            engaged = np.maximum(active.sum(0), 1)
            month = w["dates"].to_period("M")
            # Rad et al. eq. 14: divide each month's P&L by the pairs that traded during that month
            traded = pd.DataFrame(active.T, index=month).groupby(level=0).any().sum(1).clip(lower=1)
            traded = traded.reindex(month).to_numpy()
            m = to_monthly(w["dates"], net, gross)
            m = m.join(to_monthly(w["dates"], pn.sum(0) / traded, pg.sum(0) / traded).add_suffix("_employed"))
            m = m.join(to_monthly(w["dates"], pn.sum(0) / engaged, pg.sum(0) / engaged).add_suffix("_in_use"))
            monthly.append(m.rename_axis("month").reset_index().assign(**tag, spec=spec))
            wspec.append({**tag, "spec": spec, "pairs": len(ranks), "deployed": held.mean(), "window_net": np.prod(1 + net) - 1, "window_gross": np.prod(1 + gross) - 1})
            t = w["trades"]
            trades.append(t[t["rule"].eq(key[0]) & t["stop"].eq(key[1]) & t["rank"].isin(ranks)].assign(**tag, spec=spec))
        keep = cand["rank"].isin(compare_ranks(cand)).to_numpy()
        compare, acc = cand[keep], accepted[keep]
        t = w["trades"]
        t = t[t["rule"].eq("gap") & t["stop"].eq(False) & t["rank"].isin(compare["rank"])]
        ctrades.append(t.assign(**tag, accepted=t["rank"].map(dict(zip(compare["rank"], acc)))))
        n = t.groupby("rank").size().reindex(compare["rank"], fill_value=0).to_numpy()
        c = t[t["reason"] == "converged"].groupby("rank").size().reindex(compare["rank"], fill_value=0).to_numpy()
        tot = [w["sims"][("gap", False)][r][0].sum() for r in compare["rank"]]
        pairs.append(pd.DataFrame({**tag, "rank": compare["rank"].to_numpy(), "accepted": acc, "trades": n, "converged": c, "net_total": tot}))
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
    fast = cands["accepted"] & in_range(cands["half_life"])
    per_window = cands.assign(fast=fast).groupby(["period", "start"]).agg(
        screened=("screened", "first"),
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


def load_spac(dates, permnos):
    df = pd.read_parquet(DATA_PATH, columns=["PERMNO", "DlyCalDt", "DlyPrc"])
    df["near"] = df["DlyPrc"].abs().between(*NEAR_TEN).astype(float)
    near = df.set_index(["DlyCalDt", "PERMNO"])["near"].unstack().reindex(index=dates, columns=permnos).fillna(0).to_numpy() > 0.5
    named = np.zeros(near.shape, dtype=bool)
    spells = pd.read_csv(NAMES_PATH, parse_dates=["start", "end"])
    spells = spells[spells["IssuerNm"].str.contains(SPAC_PATTERN, na=False)]
    cols = pd.Index(permnos).get_indexer(spells["PERMNO"])
    for j, a, b in zip(cols, spells["start"], spells["end"]):
        if j >= 0:
            named[(dates >= a) & (dates <= b), j] = True
    sic = pd.read_csv(INDUSTRY_PATH).set_index("PERMNO")["sic"].reindex(permnos)
    named[:, (sic == 6770).to_numpy()] = True
    return named, near


def main():
    args = set(sys.argv[1:])
    by_industry = "industry" in args
    n_stocks = N_STOCKS
    out_dir = os.path.join(OUT_DIR, "robustness", "_".join(sorted(args))) if args else OUT_DIR
    global FIXED_COST, BORROW_FEE, NEXT_DAY
    if "cost20" in args:
        FIXED_COST, BORROW_FEE = 0.002, 0.01
    NEXT_DAY = "nextday" in args
    D = load_data(quotes="quoted" in args)
    dates, permnos = D["dates"], D["permnos"]
    permco = D["PC"] if "nosamecompany" in args else None
    industry = load_industry(permnos) if by_industry else None
    spac = load_spac(dates, permnos) if "nospac" in args else None
    windows = []
    for period in PERIODS:
        for start in period_starts(period):
            w = run_window(D, start, n_stocks, industry, spac, permco, spread_stop="spreadstop" in args)
            w.pop("Rt"), w.pop("cal"), w.pop("Ht", None)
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
    keep = ["monthly_returns", "trades", "candidates", "candidate_trades"] if not args else ["monthly_returns", "trades"]
    for name in keep:
        tables[name].to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    parts = [settings_text()]
    notes = []
    if by_industry:
        notes.append("  candidates restricted to pairs in the same Fama-French 48 industry (current SEC SIC codes); unmatched stocks cannot form pairs")
    if "spreadstop" in args:
        notes.append(f"  time stop replaced by a spread stop: close when the spread is more than {STOP_SD:g} formation SDs from zero (calibrated on 2010-2018), no re-entry until it crosses zero")
    if permco is not None:
        notes.append("  pairs of two share classes of the same company (same PERMCO) excluded")
    if "cost20" in args:
        notes.append("  doubled costs: 20 bp of each leg's opening value at open and close, and a 1% a year borrow fee")
    if "quoted" in args:
        notes.append("  quoted costs: each leg pays its closing quoted half-spread (ask - bid) / (ask + bid) on the day it trades, instead of the fixed 10 bp; 10 bp where no quote exists")
    if NEXT_DAY:
        notes.append("  next-day execution: every open and close happens at the close one trading day after the signal")
    if spac is not None:
        notes.append(f"  SPAC exclusion: drop a stock from a window if its CRSP name matched blank-check terms on any formation day, its current SEC SIC is 6770, or its price was between ${NEAR_TEN[0]} and ${NEAR_TEN[1]} on at least {NEAR_TEN_SHARE:.0%} of formation days")
    if notes:
        parts[0] += "\nRobustness settings, added after the frozen primary run\n" + "\n".join(notes)
    for name, t in summaries.items():
        shown = t.set_index(["period", "spec"]).astype(float).T if name == "spec_summary" else t.set_index("period")
        parts.append(f"{name}\n\n{fmt(shown)}")
    text = "\n\n\n".join(parts) + "\n"
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
