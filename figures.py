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
    """Do pairs that pass the cointegration test converge more often, and faster?"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    groups = [("accepted", "Accepted (p < 0.05)", "#257de0"), ("rejected", "Rejected", "#f47230")]
    w = 0.36
    x = np.arange(len(SAMPLES))
    panels = [
        ("Share of trades that converge", "convergence_rate_pct", "{:.0f}%", "%"),
        ("Days to converge (converged trades, median)", "days_to_converge_median", "{:.0f}", "trading days"),
        ("Net return per trade", "net_per_trade_pct", "{:+.2f}%", "%"),
    ]
    a = acc.set_index(["sample", "group"])
    for ax, (title, col, fmt, unit) in zip(axes, panels):
        for k, (grp, label, color) in enumerate(groups):
            vals = [a.loc[(SAMPLE_KEY[p], grp), col] for p in SAMPLES]
            pos = x + (k - 0.5) * (w + 0.02)
            ax.bar(pos, vals, w, color=color, label=label)
        ax.margins(y=0.15)
        pad = 0.015 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for k, (grp, label, color) in enumerate(groups):
            for xi, p in zip(x + (k - 0.5) * (w + 0.02), SAMPLES):
                v = a.loc[(SAMPLE_KEY[p], grp), col]
                ax.text(xi, v + (pad if v >= 0 else -pad), fmt.format(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=INK)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, ["2010–2018", "2019–2023"])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("First 20 accepted vs first 20 rejected pairs each portfolio, all traded the same way",
                 x=0.04, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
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


def main():
    monthly = pd.read_csv(os.path.join(RAW, "monthly_returns.csv"))
    tables = os.path.join(RES, "tables")
    cumulative_returns(monthly)
    gross_vs_net(pd.read_csv(os.path.join(tables, "1_core_results.csv")))
    accepted_vs_rejected(pd.read_csv(os.path.join(tables, "5_accepted_vs_rejected.csv")))
    trade_outcomes(pd.read_csv(os.path.join(tables, "6_trade_stats.csv")))
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
