"""Main benchmark: every strategy, several simulator seeds and horizons.

    python scripts/run_benchmark.py                      # full run (~15 min on 2 cores)
    python scripts/run_benchmark.py --seeds 0 --horizons 7   # quick check

Writes to results/:
    benchmark_runs.csv      one row per (seed, horizon, model)
    benchmark_summary.csv   mean and std over seeds
    recovery_curves.csv     error around planted events (main horizon)
    post_event.csv          WAPE in the 8 weeks after each event type
    timeline_seed0.csv      daily WAPE, ensemble weights, retrain days (seed 0)
    forecasts_seed0.parquet every forecast for seed 0 (main horizon)
    events_seed0.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adf.data.simulate import SimConfig, simulate  # noqa: E402
from adf.experiment import evaluate  # noqa: E402
from adf.metrics import wape  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"


def event_rows(frame, events, models, before=21, after=90):
    """Per event, WAPE of each model at each day offset from the event."""
    f = frame.set_index(["store", "date"]).sort_index()
    out = []
    for ev in events.itertuples():
        stores = f.index.levels[0] if ev.store == -1 else [ev.store]
        for k in range(-before, after + 1):
            d = ev.date + pd.Timedelta(days=k)
            try:
                rows = f.loc[(stores, d), :]
            except KeyError:
                continue
            y = rows["sales"].to_numpy()
            for m in models:
                out.append((ev.kind, ev.store, ev.date, k, m, np.abs(y - rows[m].to_numpy()).sum(), y.sum()))
    return pd.DataFrame(out, columns=["kind", "store", "event_date", "offset", "model", "abs_err", "sales"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--horizons", type=int, nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    horizons = args.horizons or cfg["horizons"]
    main_h = cfg["main_horizon"] if cfg["main_horizon"] in horizons else horizons[0]
    sigma = cfg["simulator"]["noise_sigma"]
    OUT.mkdir(exist_ok=True)

    tables, curves = [], []
    for seed in seeds:
        sim = simulate(SimConfig(seed=seed, **cfg["simulator"]))
        df = sim.sales.assign(open=1)
        for h in horizons:
            print(f"seed {seed}  h={h}", flush=True)
            table, res = evaluate(df, h, cfg["test_start"], cfg=cfg["strategy"])
            fr = res.frame
            # oracle: the median of the true sales distribution
            fr["oracle"] = fr["expected"] * np.exp(-0.5 * sigma**2)
            table.loc["oracle", ["WAPE", "MAE"]] = [wape(fr["sales"], fr["oracle"]),
                                                   float(np.mean(np.abs(fr["sales"] - fr["oracle"])))]
            table = table.reset_index().assign(seed=seed, horizon=h)
            tables.append(table)
            print(table[["model", "WAPE", "MASE", "retrains"]].to_string(index=False), flush=True)

            if h == main_h:
                models = [s.name for s in res.strategies] + ["oracle"]
                curves.append(event_rows(fr, sim.events, models).assign(seed=seed))
                if seed == seeds[0]:
                    ens = res.strategies[-1]
                    daily = fr.groupby("date").apply(
                        lambda g: pd.Series({m: wape(g["sales"], g[m]) for m in models}),
                        include_groups=False)
                    w = pd.DataFrame(ens.weight_log).T
                    w.columns = ["w_" + m.name for m in ens.members]
                    tl = daily.join(w)
                    for s in res.strategies:
                        if getattr(s, "retrain_dates", None):
                            tl["retrain_" + s.name] = tl.index.isin(s.retrain_dates).astype(int)
                    tl.to_csv(OUT / "timeline_seed0.csv")
                    fr.to_parquet(OUT / "forecasts_seed0.parquet", index=False)
                    sim.events.to_csv(OUT / "events_seed0.csv", index=False)

    runs = pd.concat(tables, ignore_index=True)
    runs.to_csv(OUT / "benchmark_runs.csv", index=False)
    summary = runs.groupby(["horizon", "model"]).agg(
        WAPE=("WAPE", "mean"), WAPE_std=("WAPE", "std"), MASE=("MASE", "mean"),
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), sMAPE=("sMAPE", "mean"),
        retrains=("retrains", "mean"), seconds=("seconds", "mean"))
    summary.round(4).to_csv(OUT / "benchmark_summary.csv")
    print(summary.round(4).to_string())

    if curves:
        c = pd.concat(curves, ignore_index=True)
        rc = c.groupby(["kind", "offset", "model"])[["abs_err", "sales"]].sum()
        rc["wape"] = rc["abs_err"] / rc["sales"]
        rc["wape"].reset_index().to_csv(OUT / "recovery_curves.csv", index=False)

        post = c[(c["offset"] >= 0) & (c["offset"] < 56)].groupby(["kind", "model"])[["abs_err", "sales"]].sum()
        pre = c[c["offset"] < 0].groupby(["kind", "model"])[["abs_err", "sales"]].sum()
        pe = pd.DataFrame({"wape_before": pre["abs_err"] / pre["sales"],
                           "wape_8w_after": post["abs_err"] / post["sales"]})
        pe.round(4).to_csv(OUT / "post_event.csv")
        print(pe.round(4).to_string())


if __name__ == "__main__":
    main()
