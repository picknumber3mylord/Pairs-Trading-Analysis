import os

import pandas as pd

import pipeline as pl

EXAMPLE_PATH = "data/example.csv"
OUT_PATH = "results/example_output.txt"
START = pd.Period("2018-01", "M")
N_STOCKS = 100


def main():
    df = pd.read_csv(EXAMPLE_PATH)
    tickers = df.groupby("PERMNO")["Ticker"].last()
    R, DV, HS, PC, dates, permnos = pl.load_panel(df)
    w = pl.run_window(R, DV, HS, PC, dates, permnos, START, N_STOCKS)
    w["period"] = "example"
    tables = pl.build_tables([w])

    cand = tables["candidates"].assign(ticker_a=lambda d: d["permno_a"].map(tickers), ticker_b=lambda d: d["permno_b"].map(tickers))
    trades = tables["trades"].assign(ticker_a=lambda d: d["permno_a"].map(tickers), ticker_b=lambda d: d["permno_b"].map(tickers))
    wspec = tables["window_specs"].set_index("spec")
    specs = pd.DataFrame([
        {"spec": s, **wspec.loc[s, ["pairs", "deployed", "window_net", "window_gross"]].to_dict(), **pl.trade_stats(trades[trades["spec"] == s])}
        for s in pl.SPECS
    ]).set_index("spec")
    accrej = pl.acc_rej_summary(tables["pair_outcomes"], tables["candidate_trades"]).drop(columns="period").set_index("group")

    fi, ti = pl.window_dates(dates, START)
    header = "\n".join([
        "Working example: one formation and trading window",
        f"  data: {EXAMPLE_PATH}, {df['PERMNO'].nunique()} most liquid stocks of 2017, {len(df):,} daily rows",
        f"  formation {dates[fi[0]].date()} to {dates[fi[-1]].date()} ({len(fi)} days), trading {dates[ti[0]].date()} to {dates[ti[-1]].date()} ({len(ti)} days)",
        f"  universe {w['universe']}, candidates {len(cand)}, cointegrated {int(cand['accepted'].sum())}, cointegrated with half-life <= {pl.MAX_HALF_LIFE}: {int((cand['accepted'] & (cand['half_life'] <= pl.MAX_HALF_LIFE)).sum())}",
    ])
    parts = [
        pl.settings_text().replace(f"top {pl.N_STOCKS}", f"top {N_STOCKS}"),
        header,
        "Top 20 candidate pairs\n\n" + pl.fmt(cand.head(20)[["rank", "ticker_a", "ticker_b", "dist", "pval", "half_life", "sigma", "accepted"]].set_index("rank")),
        "Results by specification (window_net and window_gross are six-month returns on committed capital)\n\n" + pl.fmt(specs.T),
        "Accepted vs rejected candidates (no time stop)\n\n" + pl.fmt(accrej.T),
        "Trades of the cointegration specification\n\n" + pl.fmt(trades[trades["spec"] == "coint"][["ticker_a", "ticker_b", "entry_date", "exit_date", "days", "reason", "gross", "net"]].reset_index(drop=True)),
    ]
    text = "\n\n\n".join(parts) + "\n"
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
