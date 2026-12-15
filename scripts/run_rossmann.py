"""Run the same line-up on the Kaggle Rossmann data.

Download train.csv from https://www.kaggle.com/c/rossmann-store-sales/data
(you need to accept the competition rules), then:

    python scripts/run_rossmann.py --path data/rossmann/train.csv --stores 100

The data runs 2013-01-01 to 2015-07-31. The default test period starts
2014-08-01, so there are 19 months to train on and 12 to replay.
Closed days (mostly Sundays) are kept in the grid but never scored.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adf.data.loaders import load_rossmann  # noqa: E402
from adf.experiment import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--stores", type=int, default=100, help="random subset size (0 = all)")
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--test-start", default="2014-08-01")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_rossmann(args.path)
    if args.stores:
        ids = df["store"].unique()
        pick = np.random.default_rng(args.seed).choice(ids, min(args.stores, len(ids)), replace=False)
        df = df[df["store"].isin(pick)]
    print(f"{df['store'].nunique()} stores, {df['date'].min().date()} to {df['date'].max().date()}")
    table, _ = evaluate(df, args.horizon, args.test_start, verbose=True)
    print(table.round(4).to_string())
    out = Path(__file__).resolve().parents[1] / "results" / f"rossmann_h{args.horizon}.csv"
    table.round(4).to_csv(out)
    print("saved", out)


if __name__ == "__main__":
    main()
