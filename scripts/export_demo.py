"""Pack the seed-0 benchmark run into docs/demo.json for the GitHub Pages replay.

    python scripts/run_benchmark.py      # writes results/
    python scripts/export_demo.py

docs/index.html plays the file back one day at a time. Forecasts are rounded
to whole units of sales to keep the file small.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "demo.json"

MODELS = [
    "seasonal_naive", "gbm_static", "gbm_periodic", "gbm_drift",
    "rls_online", "adaptive_ensemble", "oracle",
]
RETRAIN = ["gbm_periodic", "gbm_drift"]


def main():
    fr = pd.read_parquet(RES / "forecasts_seed0.parquet")
    fr["date"] = pd.to_datetime(fr["date"])
    fr = fr.sort_values(["date", "store"])
    dates = sorted(fr["date"].unique())
    stores = sorted(fr["store"].unique())

    def grid(col):
        p = fr.pivot(index="store", columns="date", values=col).loc[stores, dates]
        return p.round().astype(int).values.tolist()

    tl = pd.read_csv(RES / "timeline_seed0.csv", parse_dates=["date"]).set_index("date")
    tl = tl.loc[dates]
    ev = pd.read_csv(RES / "events_seed0.csv", parse_dates=["date"])
    day = {d: i for i, d in enumerate(dates)}
    events = [
        {"store": int(r.store), "day": day.get(r.date, -1), "kind": r.kind, "size": round(float(r.size), 3)}
        for r in ev.itertuples() if r.date in day
    ]

    out = {
        "start": str(pd.Timestamp(dates[0]).date()),
        "days": len(dates),
        "stores": [int(s) for s in stores],
        "horizon": 7,
        "models": MODELS,
        "sales": grid("sales"),
        "forecast": {m: grid(m) for m in MODELS},
        "retrain": {m: [int(i) for i, v in enumerate(tl[f"retrain_{m}"]) if v] for m in RETRAIN},
        "weights": [round(float(w), 3) for w in tl["w_gbm_drift"]],
        "events": events,
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), {len(dates)} days x {len(stores)} stores")


if __name__ == "__main__":
    main()
