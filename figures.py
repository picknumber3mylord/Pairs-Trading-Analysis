"""Presentation figures. Run after pipeline.py and tables.py; writes results/figures/*.png."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW = "output"
RES = "results"
OUT = os.path.join(RES, "figures")
SPECS = ["distance", "coint", "coint_hl", "coint_stop", "combined"]
NAMES = {"distance": "Distance", "coint": "Cointegration", "coint_hl": "Half-life filter",
         "coint_stop": "Time stop", "combined": "Combined"}
COLORS = dict(zip(SPECS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SAMPLES = {"dev": "2010–2018 (development)", "oos": "2019–2023 (out-of-sample)"}
SAMPLE_KEY = {"dev": "2010-2018", "oos": "2019-2023"}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "legend.labelcolor": INK, "figure.dpi": 150,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Slide-deck style (Google Slides theme: Garamond, navy and light blue, as on the time stop slide)
DECK_NAVY, DECK_LIGHT, DECK_INK = "#1A4687", "#A9BCDA", "#333333"
DECK_PERIODS = {"dev": "2010–2018 (development)", "oos": "2019–2023 (out-of-sample test)"}


def deck_font():
    """Use the macOS system Garamond (closest match to the deck's EB Garamond); fall back to any serif."""
    from matplotlib import font_manager
    ttc = "/System/Library/PrivateFrameworks/FontServices.framework/Versions/A/Resources/Fonts/ApplicationSupport/Garamond.ttc"
    if not os.path.exists(ttc):
        return "serif"
    from fontTools.ttLib import TTCollection
    cache = os.path.join(RAW, "fonts")
    os.makedirs(cache, exist_ok=True)
    for i, face in enumerate(TTCollection(ttc).fonts):
        path = os.path.join(cache, f"Garamond-{i}.ttf")
        if not os.path.exists(path):
            face.save(path)
        font_manager.fontManager.addfont(path)
    return "Garamond"


def deck_style():
    return plt.rc_context({
        "font.family": deck_font(), "font.size": 15, "axes.edgecolor": DECK_INK, "axes.labelcolor": DECK_INK,
        "xtick.color": DECK_INK, "ytick.color": DECK_INK, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#E6E6E6", "axes.axisbelow": True, "axes.unicode_minus": True, "legend.labelcolor": DECK_INK,
        "savefig.dpi": 200,
    })


def signed(v, fmt):
    """Format with a true minus sign, as the slides do."""
    return fmt.format(v).replace("-", "−")


def cumulative_returns(monthly):
    """Growth of $1 committed per pair slot, net of costs, across both samples."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ends = []
    for spec in SPECS:
        m = monthly[monthly["spec"] == spec].sort_values("month")
        x = pd.PeriodIndex(m["month"], freq="M").to_timestamp(how="end")
        y = (1 + m["net"]).cumprod()
        ax.plot(x, y, color=COLORS[spec], lw=2, label=NAMES[spec])
        ends.append((y.iloc[-1], spec, x[-1]))
    ends.sort()
    span = max(e[0] for e in ends) - min(e[0] for e in ends)
    last_y = -np.inf
    for y, spec, x in ends:  # direct end labels, nudged apart so they never overlap
        y_txt = max(y, last_y + max(0.012, span * 0.09))
        ax.text(x + pd.Timedelta(days=60), y_txt, f"{NAMES[spec]}  {y - 1:+.1%}", va="center", color=INK, fontsize=9.5)
        last_y = y_txt
    split = pd.Timestamp("2019-01-01")
    ax.axvline(split, color=INK2, lw=1, ls="--")
    ax.text(split, ax.get_ylim()[1], "  parameters frozen,\n  out-of-sample starts", va="top", color=INK2, fontsize=9)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_ylabel("Value of $1, net of costs")
    ax.set_title("Cumulative net return by strategy, 2010–2023")
    ax.legend(loc="upper left", ncol=5, bbox_to_anchor=(0, -0.08))
    ax.set_xlim(right=pd.Timestamp("2025-10-31"))
    ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2010, 2025, 2)]), [str(y) for y in range(2010, 2025, 2)])
    save(fig, "1_cumulative_net_return.png")


def bp(v):
    return f"{v:.1f}" if abs(v) < 1 else f"{v:.0f}"


def gross_vs_net(core):
    """Mean monthly return before and after costs, per strategy and sample."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    w = 0.36
    for ax, (period, title) in zip(axes, SAMPLES.items()):
        s = core[(core["sample"] == SAMPLE_KEY[period])].set_index("row").loc[[NAMES[x] for x in SPECS]]
        x = np.arange(len(SPECS))
        gross, net = s["mean_monthly_gross_bp"], s["mean_monthly_net_bp"]
        ax.bar(x - w / 2 - 0.01, gross, w, color="#257de0", label="Before costs")
        ax.bar(x + w / 2 + 0.01, net, w, color="#f47230", label="After costs")
        for xi, g, n, t in zip(x, gross, net, s["nw_t"]):
            ax.text(xi - w / 2, g + (0.6 if g >= 0 else -0.6), bp(g), ha="center", va="bottom" if g >= 0 else "top", fontsize=9, color=INK)
            ax.text(xi + w / 2, n + (0.6 if n >= 0 else -0.6), bp(n), ha="center", va="bottom" if n >= 0 else "top", fontsize=9, color=INK)
            ax.text(xi, -14.5, f"t = {t:.1f}", ha="center", fontsize=8.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [NAMES[s_] for s_ in SPECS], rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean monthly return (bp)")
    axes[0].set_ylim(-16, 34)
    axes[0].legend(loc="upper left")
    fig.suptitle("Costs take away most of the gross return; no net return is significant (t = Newey-West t-stat, net)",
                 x=0.06, ha="left", fontsize=11, color=INK2)
    save(fig, "2_gross_vs_net_monthly.png")


def accepted_vs_rejected(acc):
    """Appendix: do pairs that pass the cointegration test converge more often, and faster? (deck style)"""
    a = acc.set_index(["sample", "group"])
    get = lambda grp, col: [a.loc[(SAMPLE_KEY[p], grp), col] for p in SAMPLES]
    names = ("Accepted (p < 0.05)", "Rejected")
    with deck_style():
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        panels = [("Share of trades that converge", "convergence_rate_pct", "{:.0f}%", "% of trades"),
                  ("Days to converge (median)", "days_to_converge_median", "{:.0f}", "trading days"),
                  ("Net return per trade", "net_per_trade_pct", "{:+.2f}%", "% per trade")]
        for ax, (title, col, fmt, unit) in zip(axes, panels):
            paired_bars(ax, ["2010–2018", "2019–2023"], get("accepted", col), get("rejected", col), names, fmt, title, unit)
        deck_legend(fig, axes[0])
        save(fig, "3_accepted_vs_rejected.png")


def trade_outcomes(ts):
    """Winning and losing trades are both large; the share that converges decides the result."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    w = 0.36
    for ax, (period, title) in zip(axes, SAMPLES.items()):
        s = ts[ts["sample"] == SAMPLE_KEY[period]].set_index("strategy").loc[[NAMES[x] for x in SPECS]]
        x = np.arange(len(SPECS))
        won, lost = s["net_converged_trade_pct"], s["net_failed_trade_pct"]
        ax.bar(x - w / 2 - 0.01, won, w, color="#00b894", label="Converged trades")
        ax.bar(x + w / 2 + 0.01, lost, w, color="#ec4647", label="Trades that did not converge")
        for xi, a, b, c in zip(x, won, lost, s["convergence_rate_pct"]):
            ax.text(xi - w / 2, a + 0.15, f"{a:+.1f}", ha="center", va="bottom", fontsize=9, color=INK)
            ax.text(xi + w / 2, b - 0.15, f"{b:+.1f}", ha="center", va="top", fontsize=9, color=INK)
            ax.text(xi, 8.3, f"{c:.0f}%\nconverge", ha="center", va="top", fontsize=8.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [NAMES[s_] for s_ in SPECS], rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean net return per trade (%)")
    axes[0].set_ylim(-8.5, 9)
    axes[0].legend(loc="lower left", fontsize=9)
    save(fig, "4_trade_outcomes.png")


def paired_bars(ax, labels, left, right, names, fmt, title, unit, ylim=None):
    """Two bars per group (navy, then light blue) with values printed on the bars, in the deck style."""
    x = np.arange(len(labels))
    w = 0.36
    for k, (vals, name, color) in enumerate(zip((left, right), names, (DECK_NAVY, DECK_LIGHT))):
        ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=color, label=name)
    ax.margins(y=0.16)
    lo, hi = ylim or ax.get_ylim()
    if lo > 0:
        lo = 0
    ax.set_ylim(lo, hi)
    pad = 0.015 * (hi - lo)
    for k, vals in enumerate((left, right)):
        for xi, v in zip(x + (k - 0.5) * (w + 0.02), vals):
            ax.text(xi, v + (pad if v >= 0 else -pad), signed(v, fmt), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=14, color=DECK_INK)
    ax.axhline(0, color=DECK_INK, lw=0.9)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: signed(v, "{:g}")))
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=DECK_NAVY, pad=12)
    ax.set_ylabel(unit)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def deck_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=15, bbox_to_anchor=(0.5, 0))


def half_life_filter(trades, cands):
    """Appendix: within the cointegration strategy, trades in pairs the 2-30 day filter keeps vs removes (deck style)."""
    hl = cands.set_index(["start", "rank"])["half_life"]
    t = trades[trades["spec"] == "coint"].copy()
    t["keep"] = hl.reindex(pd.MultiIndex.from_frame(t[["start", "rank"]])).between(2, 30).to_numpy()
    t["conv"] = t["reason"].eq("converged")
    get = lambda keep, f: [f(t[(t["period"] == p) & (t["keep"] == keep)]) for p in SAMPLES]
    labels = ["2010–2018", "2019–2023"]
    names = ("Kept (half-life 2–30 days)", "Removed (mostly under 2 days)")
    with deck_style():
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        paired_bars(axes[0], labels, get(True, lambda d: 100 * d["conv"].mean()), get(False, lambda d: 100 * d["conv"].mean()),
                    names, "{:.0f}%", "Share of trades that converge", "% of trades")
        paired_bars(axes[1], labels, get(True, lambda d: d.loc[d["conv"], "days"].median()),
                    get(False, lambda d: d.loc[d["conv"], "days"].median()), names, "{:.0f}", "Days to converge (median)", "trading days")
        paired_bars(axes[2], labels, get(True, lambda d: 100 * d["net"].mean()), get(False, lambda d: 100 * d["net"].mean()),
                    names, "{:+.2f}%", "Net return per trade", "% per trade")
        deck_legend(fig, axes[0])
        save(fig, "5_half_life_filter.png")


def time_stop_cut(trades):
    """Appendix: trades the time stop closed, and the same trades held with no stop (deck style)."""
    s = trades[(trades["spec"] == "coint_stop") & (trades["reason"] == "stop")]
    n = trades[trades["spec"] == "coint"][["start", "rank", "entry", "reason", "net"]]
    x = s.merge(n, on=["start", "rank", "entry"], suffixes=("", "_held"))
    x["later"] = np.where(x["reason_held"].eq("converged"), "win", "lose")
    groups = [("win", "Would have converged"), ("lose", "Would have failed")]
    with deck_style():
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (period, title) in zip(axes, DECK_PERIODS.items()):
            d = x[x["period"] == period]
            share = [100 * (d["later"] == g).mean() for g, _ in groups]
            labels = [f"{name}\n{sh:.0f}% of stopped trades" for (_, name), sh in zip(groups, share)]
            at_stop = [100 * d.loc[d["later"] == g, "net"].mean() for g, _ in groups]
            held = [100 * d.loc[d["later"] == g, "net_held"].mean() for g, _ in groups]
            paired_bars(ax, labels, at_stop, held, ("Closed by the 4× stop", "Held with no stop"), "{:+.1f}%", title,
                        "% per trade", ylim=(-7.8, 5.6))
        deck_legend(fig, axes[0])
        save(fig, "6_time_stop_cut.png")


def volatility(core):
    """One chart per period: annual volatility of monthly net returns, in the slide deck's navy style."""
    files = {"dev": "7_volatility_2010_2018.png", "oos": "8_volatility_2019_2023.png"}
    labels = ["Distance", "Cointegration", "Half-life\nfilter", "Time stop", "Combined"]
    for period, title in SAMPLES.items():
        s = core[core["sample"] == SAMPLE_KEY[period]].set_index("row").loc[[NAMES[x] for x in SPECS]]
        vol = s["annual_vol_pct"].to_numpy()
        with deck_style(), plt.rc_context({"axes.grid": False}):
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            x = np.arange(len(SPECS))
            ax.bar(x, vol, 0.55, color=DECK_NAVY)
            for xi, v in zip(x, vol):
                ax.text(xi, v + 0.05, f"{v:.1f}%", ha="center", va="bottom", fontsize=12, color=DECK_INK)
            ax.set_xticks(x, labels, color=DECK_INK, fontsize=12)
            ax.tick_params(axis="x", length=0, pad=6)
            ax.set_yticks([])
            ax.set_ylim(0, 3.5)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#7F7F7F")
            ax.set_title(f"Annual volatility of monthly net returns, {SAMPLE_KEY[period].replace('-', '–')}", loc="left", fontsize=14, fontweight="bold", color=DECK_NAVY)
            save(fig, files[period])


def main():
    monthly = pd.read_csv(os.path.join(RAW, "monthly_returns.csv"))
    trades = pd.read_csv(os.path.join(RAW, "trades.csv"))
    cands = pd.read_csv(os.path.join(RAW, "candidates.csv"))
    tables = os.path.join(RES, "tables")
    cumulative_returns(monthly)
    gross_vs_net(pd.read_csv(os.path.join(tables, "1_core_results.csv")))
    volatility(pd.read_csv(os.path.join(tables, "1_core_results.csv")))
    accepted_vs_rejected(pd.read_csv(os.path.join(tables, "5_accepted_vs_rejected.csv")))
    trade_outcomes(pd.read_csv(os.path.join(tables, "6_trade_stats.csv")))
    half_life_filter(trades, cands)
    time_stop_cut(trades)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
