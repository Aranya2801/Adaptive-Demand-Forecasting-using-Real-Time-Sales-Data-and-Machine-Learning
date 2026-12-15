"""Figures for the README, built from the CSVs in results/.

    python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, DARK, MID = "#a8a8a8", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 9.5, "axes.edgecolor": MID, "axes.labelcolor": DARK,
    "xtick.color": MID, "ytick.color": MID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False,
})

PRETTY = {
    "seasonal_naive": "seasonal naive", "same_dow_mean": "same-weekday mean",
    "gbm_static": "GBM, fit once", "gbm_periodic": "GBM, refit every 30 d",
    "gbm_drift": "GBM, refit on drift", "gbm_drift_bc": "GBM, drift + bias corr.",
    "rls_online": "online RLS", "adaptive_ensemble": "adaptive ensemble", "oracle": "oracle",
}


def benchmark():
    s = pd.read_csv(RES / "benchmark_summary.csv")
    s = s[s["horizon"] == 7].set_index("model")
    oracle = s.loc["oracle", "WAPE"]
    s = s.drop("oracle").sort_values("WAPE", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = [ORANGE if m == "adaptive_ensemble" else BLUE for m in s.index]
    ax.barh([PRETTY[m] for m in s.index], s["WAPE"], xerr=s["WAPE_std"], color=colors, height=0.6,
            error_kw=dict(ecolor=MID, lw=1, capsize=2))
    ax.axvline(oracle, color=DARK, ls="--", lw=1)
    ax.text(oracle, len(s) - 0.4, " oracle (noise floor)", color=DARK, fontsize=8, va="bottom")
    for i, v in enumerate(s["WAPE"]):
        ax.text(v + s["WAPE_std"].iloc[i] + 0.003, i, f"{v:.3f}", va="center", fontsize=8, color=DARK)
    ax.set_xlabel("WAPE, 7-day-ahead (mean of 5 seeds, bars = std)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s["WAPE"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIG / "benchmark_h7.png")


def timeline():
    tl = pd.read_csv(RES / "timeline_seed0.csv", parse_dates=[0], index_col=0)
    ev = pd.read_csv(RES / "events_seed0.csv", parse_dates=["date"])
    shock = ev.loc[ev["kind"] == "global_shock", "date"]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    series = [("gbm_static", GRAY), ("gbm_periodic", BLUE), ("gbm_drift", ORANGE), ("adaptive_ensemble", AQUA)]
    for m, c in series:
        ax.plot(tl.index, tl[m].rolling(14).mean(), color=c, label=PRETTY[m], lw=1.6)
    for d in shock:
        ax.axvline(d, color=DARK, lw=1, ls=":")
        ax.text(d + pd.Timedelta(days=12), ax.get_ylim()[1] * 0.97, "global shock", fontsize=8, va="top",
                color=DARK)
    if "retrain_gbm_drift" in tl:
        rd = tl.index[tl["retrain_gbm_drift"] == 1]
        y0 = ax.get_ylim()[0]
        ax.plot(rd, [y0] * len(rd), "^", color=ORANGE, ms=8, clip_on=False, label="drift retrain")
    ax.set_ylabel("WAPE, 14-day rolling")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    ax.set_title("Seed 0, h=7: error over the two test years", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "timeline_seed0.png")


def recovery():
    rc = pd.read_csv(RES / "recovery_curves.csv")
    kinds = [("level_shift", "Store level shift (-40% to +40%)"), ("global_shock", "Global shock (-35%)")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=False)
    series = [("gbm_static", GRAY), ("gbm_drift", ORANGE), ("rls_online", BLUE), ("adaptive_ensemble", AQUA)]
    for ax, (k, title) in zip(axes, kinds):
        d = rc[rc["kind"] == k].pivot(index="offset", columns="model", values="wape")
        d = d.rolling(7, center=True, min_periods=1).mean()
        for m, c in series:
            ax.plot(d.index, d[m], color=c, label=PRETTY[m], lw=1.6)
        ax.plot(d.index, d["oracle"], color=DARK, ls="--", lw=1, label="oracle")
        ax.axvline(0, color=MID, lw=0.8)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("days since event")
    axes[0].set_ylabel("WAPE (7-day smoothed)")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "recovery_curves.png")


def weights():
    tl = pd.read_csv(RES / "timeline_seed0.csv", parse_dates=[0], index_col=0)
    wcols = [c for c in tl if c.startswith("w_")]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for c, col in zip(wcols, [BLUE, ORANGE, AQUA]):
        name = c[2:]
        ax.plot(tl.index, tl[c], color=col, label=PRETTY.get(name, name), lw=1.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean weight")
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    ax.set_title("Hedge weights, averaged over the 40 stores (seed 0)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "ensemble_weights.png")


def cost():
    path = RES / "ablation_cost.csv"
    if not path.exists():
        return
    a = pd.read_csv(path)
    per = a[a["model"].str.startswith("periodic")].sort_values("retrains")
    dr = a[a["model"].str.startswith("drift")].sort_values("retrains")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(per["retrains"], per["WAPE"], "-o", color=BLUE, ms=6, label="refit every N days")
    ax.plot(dr["retrains"], dr["WAPE"], "-s", color=ORANGE, ms=6, label="refit on Page-Hinkley alarm")
    for _, r in per.iterrows():
        ax.annotate(r["model"].split("=")[1] + " d", (r["retrains"], r["WAPE"]), textcoords="offset points",
                    xytext=(-6, -12), fontsize=7.5, color=BLUE)
    for _, r in dr.iterrows():
        ax.annotate("thr " + r["model"].split("=")[1], (r["retrains"], r["WAPE"]), textcoords="offset points",
                    xytext=(6, 3), fontsize=7.5, color=ORANGE)
    ax.set_xlabel("refits over 2 test years")
    ax.set_ylabel("WAPE (h=7, validation seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "retrain_cost.png")


def example():
    fr = pd.read_parquet(RES / "forecasts_seed0.parquet")
    ev = pd.read_csv(RES / "events_seed0.csv", parse_dates=["date"])
    shifts = ev[(ev["kind"] == "level_shift") & (ev["size"] < 0)].sort_values("size")
    e = shifts.iloc[0]
    s = fr[(fr["store"] == e["store"]) & (fr["date"].between(e["date"] - pd.Timedelta(days=35),
                                                            e["date"] + pd.Timedelta(days=70)))]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(s["date"], s["sales"], color=GRAY, lw=1.2, label="actual")
    ax.plot(s["date"], s["gbm_static"], color=BLUE, lw=1.4, label=PRETTY["gbm_static"])
    ax.plot(s["date"], s["adaptive_ensemble"], color=ORANGE, lw=1.4, label=PRETTY["adaptive_ensemble"])
    ax.axvline(e["date"], color=DARK, lw=1, ls=":")
    ax.set_title(f"Store {int(e['store'])}: sales drop {abs(e['size']):.0%} overnight (7-day-ahead forecasts)",
                 loc="left", fontsize=10)
    ax.set_ylabel("daily sales")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "example_level_shift.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (benchmark, timeline, recovery, weights, cost, example):
        f()
        print("ok", f.__name__)
