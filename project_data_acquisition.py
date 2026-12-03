import argparse
import os
import pandas as pd
import numpy as np

from pathlib import Path


def month_starts(start, stop):
    """
    The first calendar day of every month from start to stop (inclusive).
    If start is not already the 1st, the first period begins on the next 1st.
    Each of these dates is the start of one trading period.
    """
    starts = pd.date_range(pd.Timestamp(start), pd.Timestamp(stop), freq="MS")
    if len(starts) == 0:
        raise ValueError(f"No month-start dates between {start} and {stop}")
    return starts


def period_bounds(period_start, formation_months=12, trading_months=6):
    """Formation start, trading start and trading end dates for one period."""
    period_start = pd.Timestamp(period_start)
    formation_start = period_start - pd.DateOffset(months=formation_months)
    trading_end = period_start + pd.DateOffset(months=trading_months) - pd.Timedelta(days=1)
    return formation_start, period_start, trading_end


# ------------------------------------------------------------------------------------------------
# Download
# ------------------------------------------------------------------------------------------------
def _download_crsp(conn, first_day, last_day, verbose=True):
    """Download daily data for every ordinary stock between two dates, one calendar year at a time."""
    # shrcd 10 and 11 are CRSP's codes for ordinary common shares (no ETFs, ADRs, etc.).
    query = """
        SELECT a.permno, b.permco, b.siccd, b.comnam, b.ticker, a.date, a.prc, a.ret, a.vol, a.shrout, a.bid, a.ask, b.exchcd, i.sprtrn
        FROM crsp.dsf AS a
        JOIN crsp.msenames AS b
          ON a.permno = b.permno
         AND a.date BETWEEN b.namedt AND b.nameendt
        LEFT JOIN crsp.dsi AS i ON a.date = i.date
        WHERE a.date BETWEEN %(first_day)s AND %(last_day)s
          AND b.shrcd IN (10, 11)
          AND b.exchcd IN (1, 2, 3)
    """
    chunks = []
    chunk_start = pd.Timestamp(first_day)
    last_day = pd.Timestamp(last_day)
    while chunk_start <= last_day:
        chunk_end = min(chunk_start + pd.DateOffset(years=1) - pd.Timedelta(days=1), last_day)
        if verbose:
            print(f"  downloading {chunk_start.date()} to {chunk_end.date()} ...")
        df = conn.raw_sql(query,
                          params={"first_day": chunk_start.date(), "last_day": chunk_end.date()},
                          date_cols=["date"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.drop_duplicates(["permno", "date"])

        # CRSP stores a NEGATIVE price when there was no closing trade (it shows the bid/ask
        # average instead). We only care about the size of the price, so drop the minus sign,
        # but remember which days it happened on so the audit can report them.
        df["no_close"] = df["prc"] < 0
        df["prc"] = df["prc"].abs()
        chunks.append(df)
        chunk_start = chunk_end + pd.Timedelta(days=1)

    raw = pd.concat(chunks, ignore_index=True)
    # smaller number types keep a multi-year download comfortably in memory
    raw = raw.astype({"permno": "int32", "vol": "float32", "shrout": "float32"})
    # sorted by date so build_period_data can slice any window quickly
    return raw.sort_values(["date", "permno"]).reset_index(drop=True)


def retrieve_crsp_range(conn, start, stop, formation_months=12, trading_months=6,
                        cache_path=None, verbose=True):
    """
    Download, ONCE, all the daily CRSP data needed for every period that starts on the first
    day of a month between start and stop.

    That is: from (first period start - formation_months) to (last period start + trading_months).
    Pass the result to build_period_data() / run_backtest() instead of hitting WRDS once per period.

    cache_path : optional file name. If it exists and covers the dates needed, it is loaded
                 instead of downloading; otherwise the fresh download is saved there.
    """
    starts = month_starts(start, stop)
    first_day = period_bounds(starts[0], formation_months, trading_months)[0]
    last_day = period_bounds(starts[-1], formation_months, trading_months)[2]

    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_pickle(cache_path)
        if (
            cached["first_day"] <= first_day
            and cached["last_day"] >= last_day
            and {"permco", "siccd", "comnam", "ticker", "bid", "ask", "exchcd", "sprtrn"}.issubset(cached["data"].columns)
        ):
            if verbose:
                print(f"Loaded cached download from {cache_path} "
                      f"({cached['first_day'].date()} to {cached['last_day'].date()})")
            return cached["data"]
        if verbose:
            print(f"Cache {cache_path} does not cover {first_day.date()} to {last_day.date()}; re-downloading")

    if verbose:
        print(f"{len(starts)} trading periods ({starts[0].date()} ... {starts[-1].date()}); "
              f"downloading {first_day.date()} to {last_day.date()}")
    raw = _download_crsp(conn, first_day, last_day, verbose=verbose)

    if cache_path is not None:
        pd.to_pickle({"first_day": first_day, "last_day": last_day, "data": raw}, cache_path)
        if verbose:
            print(f"Saved download to {cache_path}")
    if verbose:
        print(f"Done: {len(raw):,} stock-days, {raw['permno'].nunique():,} stocks")
    return raw


# ------------------------------------------------------------------------------------------------
# Data audit
# ------------------------------------------------------------------------------------------------
def _stock_missing_table(df, calendar):
    """
    Per-stock count of missing closing prices measured against a calendar of trading days.
    A stock is missing a closing price on a day if ...
      nan_prc         : its row is there but prc is empty (NaN)
      gap_days        : the day is between its first and last row but it has no row at all
      not_listed_days : the day is before its first row or after its last row
                        (listed late / delisted early inside the window)
    The three never overlap, so they add up to missing_total.
    """
    by_stock = df.groupby("permno")
    days_present = by_stock.size()
    first_pos = calendar.get_indexer(by_stock["date"].min())
    last_pos = calendar.get_indexer(by_stock["date"].max())
    listed_span = last_pos - first_pos + 1              # days from first to last row, inclusive

    table = pd.DataFrame({
        "days_present": days_present,
        "nan_prc": df["prc"].isna().groupby(df["permno"]).sum(),
        "gap_days": listed_span - days_present.to_numpy(),
        "not_listed_days": len(calendar) - listed_span,
        "nan_ret": df["ret"].isna().groupby(df["permno"]).sum(),
    })
    if "no_close" in df.columns:
        table["no_close_days"] = df["no_close"].groupby(df["permno"]).sum()
    else:
        table["no_close_days"] = 0
    table["missing_total"] = table["nan_prc"] + table["gap_days"] + table["not_listed_days"]
    table["pct_missing"] = 100 * table["missing_total"] / len(calendar)
    return table.astype({c: "int64" for c in table.columns if c != "pct_missing"})


def audit_missing_prices(df, label="", verbose=True, top=10):
    """
    Audit the DAILY CLOSING PRICE (prc) of a long stock-day table for missing values.

    A missing value is a stock-day with no usable closing price: an empty (NaN) price, or a
    trading day on which the stock has no row at all (split into gaps inside its life vs days
    before it listed / after it delisted).

    Returns a dict with
        summary    : headline numbers (dict)
        by_stock   : one row per stock with its counts of missing values (DataFrame)
        by_period  : the same headline numbers for formation and trading separately (DataFrame)
        nan_rows   : the exact (permno, date) rows whose prc is NaN (DataFrame)
    Also prints a readable report when verbose=True.

    Extra memo lines: empty RETURNS (normalize() treats these as 0%) and days with no closing
    trade (CRSP's negative price convention).
    """
    cols = [c for c in ["permno", "date", "prc", "ret", "no_close", "period"] if c in df.columns]
    df = df[cols]
    calendar = pd.DatetimeIndex(np.sort(df["date"].unique()))
    by_stock = _stock_missing_table(df, calendar)

    def headline(table):
        return {
            "stocks": len(table),
            "stocks_with_missing_prc": int((table["missing_total"] > 0).sum()),
            "missing_prc_values": int(table["missing_total"].sum()),
            "stocks_nan_prc": int((table["nan_prc"] > 0).sum()),
            "nan_prc_values": int(table["nan_prc"].sum()),
            "stocks_with_gaps": int((table["gap_days"] > 0).sum()),
            "gap_values": int(table["gap_days"].sum()),
            "stocks_partial_window": int((table["not_listed_days"] > 0).sum()),
            "not_listed_values": int(table["not_listed_days"].sum()),
            "stocks_complete": int((table["missing_total"] == 0).sum()),
            "stocks_nan_ret": int((table["nan_ret"] > 0).sum()),
            "nan_ret_values": int(table["nan_ret"].sum()),
            "stocks_no_close": int((table["no_close_days"] > 0).sum()),
            "no_close_values": int(table["no_close_days"].sum()),
        }

    summary = {"label": label, "first_date": calendar[0], "last_date": calendar[-1],
               "trading_days": len(calendar), **headline(by_stock)}

    # the same numbers for each period (every stock in the window is counted, so a stock that
    # is absent for a whole period shows up as missing for all of that period's days)
    by_period = None
    if "period" in df.columns:
        rows = {}
        for period_name in [p for p in ["formation", "trading"] if p in set(df["period"])]:
            sub = df[df["period"] == period_name]
            sub_calendar = pd.DatetimeIndex(np.sort(sub["date"].unique()))
            table = _stock_missing_table(sub, sub_calendar).reindex(by_stock.index)
            absent = table["days_present"].isna()
            table.loc[absent, ["days_present", "nan_prc", "gap_days", "nan_ret", "no_close_days"]] = 0
            table.loc[absent, "not_listed_days"] = len(sub_calendar)
            table["missing_total"] = table["nan_prc"] + table["gap_days"] + table["not_listed_days"]
            rows[period_name] = {"trading_days": len(sub_calendar), **headline(table)}
        by_period = pd.DataFrame(rows).T

    nan_rows = df.loc[df["prc"].isna(), [c for c in ["permno", "date", "period"] if c in df.columns]]
    nan_rows = nan_rows.sort_values(["permno", "date"]).reset_index(drop=True)

    if verbose:
        s = summary
        n = max(s["stocks"], 1)
        print(f"DATA AUDIT - daily closing price (prc){' - ' + label if label else ''}")
        print(f"  Window: {s['first_date'].date()} to {s['last_date'].date()}, "
              f"{s['trading_days']} trading days, {s['stocks']:,} stocks")
        print(f"  Stocks with at least one missing closing price: "
              f"{s['stocks_with_missing_prc']:,} of {s['stocks']:,} ({100 * s['stocks_with_missing_prc'] / n:.1f}%)")
        print(f"  Total missing closing prices (stock-days):      {s['missing_prc_values']:,}")
        print(f"      empty (NaN) price on an existing row:   {s['nan_prc_values']:>9,}  in {s['stocks_nan_prc']:,} stocks")
        print(f"      no row on a day inside the stock's life: {s['gap_values']:>8,}  in {s['stocks_with_gaps']:,} stocks")
        print(f"      day before listing / after delisting:   {s['not_listed_values']:>9,}  in {s['stocks_partial_window']:,} stocks")
        print(f"  Stocks with a complete price history: {s['stocks_complete']:,}")
        print(f"  Memo: empty daily returns {s['nan_ret_values']:,} (in {s['stocks_nan_ret']:,} stocks); "
              f"days with no closing trade {s['no_close_values']:,} (in {s['stocks_no_close']:,} stocks)")
        if by_period is not None:
            show = by_period[["trading_days", "stocks_with_missing_prc", "missing_prc_values",
                              "nan_prc_values", "gap_values", "not_listed_values"]]
            print("  By period:")
            print("    " + show.to_string().replace("\n", "\n    "))
        worst = by_stock[by_stock["missing_total"] > 0].sort_values("missing_total", ascending=False).head(top)
        if len(worst):
            print(f"  Stocks with the most missing prices (top {len(worst)}; full table in result['by_stock']):")
            print("    " + worst[["days_present", "nan_prc", "gap_days", "not_listed_days",
                                  "missing_total"]].to_string().replace("\n", "\n    "))

    return {"summary": summary, "by_stock": by_stock, "by_period": by_period, "nan_rows": nan_rows}




def main():
    parser = argparse.ArgumentParser(description="Download CRSP daily data through WRDS")
    parser.add_argument("--username", default=os.getenv("WRDS_USERNAME"))
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--stop", default="2023-07-01", help="Last cohort start; July 2023 ends December 2023")
    parser.add_argument("--output", default="data/crsp_data.pkl")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    # A valid cache needs no WRDS connection.
    first = period_bounds(month_starts(args.start, args.stop)[0])[0]
    last = period_bounds(month_starts(args.start, args.stop)[-1])[2]
    required = {"permco", "siccd", "comnam", "ticker", "bid", "ask", "exchcd", "sprtrn"}
    cached = pd.read_pickle(args.output) if Path(args.output).exists() else None
    if isinstance(cached, dict) and cached["first_day"] <= first and cached["last_day"] >= last and required.issubset(cached["data"].columns):
        raw = cached["data"]
    else:
        import wrds
        conn = wrds.Connection(**({"wrds_username": args.username} if args.username else {}))
        try:
            raw = retrieve_crsp_range(conn, args.start, args.stop, cache_path=args.output)
        finally:
            conn.close()
    lookup = raw.sort_values("date").drop_duplicates("permno", keep="last")[["permno", "permco", "comnam", "ticker", "siccd"]].set_index("permno")
    lookup.to_pickle(Path(args.output).parent / "permno_lookup.pkl")
    if args.audit:
        audit_missing_prices(raw)

if __name__ == "__main__":
    main()
