"""Ablations at h=7 on validation seeds 100-102. Each block only builds the strategies it needs.

    python scripts/run_ablations.py

Writes results/ablation_*.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adf.data.simulate import SimConfig, simulate  # noqa: E402
from adf.experiment import evaluate  # noqa: E402
from adf.models.baselines import SameWeekdayMean  # noqa: E402
from adf.models.gbm import GBMForecaster  # noqa: E402
from adf.models.online import OnlineRLS  # noqa: E402
from adf.stream import HedgeEnsemble, ModelStrategy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
H = 7
TEST_START = "2022-01-01"
# tuning happens on seeds the benchmark never uses (it reports seeds 0-4)
SEEDS = [100, 101, 102]


def target_block():
    return [
        ModelStrategy(GBMForecaster("raw"), name="raw/static"),
        ModelStrategy(GBMForecaster("raw"), name="raw/drift", retrain="drift"),
        ModelStrategy(GBMForecaster("raw"), name="raw/periodic", retrain="periodic"),
        ModelStrategy(GBMForecaster("level"), name="level/static"),
        ModelStrategy(GBMForecaster("level"), name="level/drift", retrain="drift"),
        ModelStrategy(GBMForecaster("level"), name="level/periodic", retrain="periodic"),
        ModelStrategy(GBMForecaster("raw", half_life=90), name="raw/periodic+recency", retrain="periodic"),
    ]


def cost_block():
    out = []
    for th in (0.5, 0.75, 1.5, 3.0, 6.0):
        out.append(ModelStrategy(GBMForecaster(), name=f"drift ph={th}", retrain="drift", ph_threshold=th))
    for every in (14, 30, 90, 180):
        out.append(ModelStrategy(GBMForecaster(), name=f"periodic every={every}", retrain="periodic",
                                 every=every))
    return out


def rls_block():
    return [ModelStrategy(OnlineRLS(H, lam=lam), name=f"rls lam={lam}", online=True)
            for lam in (0.95, 0.98, 0.99, 0.995, 0.999, 1.0)]


def ensemble_block():
    sdm = ModelStrategy(SameWeekdayMean())
    static = ModelStrategy(GBMForecaster(), name="gbm_static")
    drift = ModelStrategy(GBMForecaster(), name="gbm_drift", retrain="drift")
    drift_bc = ModelStrategy(GBMForecaster(), name="gbm_drift_bc", retrain="drift", bias_alpha=0.1)
    rls = ModelStrategy(OnlineRLS(H, lam=0.995), name="rls_online", online=True)
    members = [sdm, static, drift, drift_bc, rls]
    ens = []
    for eta in (0.5, 2.0, 8.0):
        for gamma in (0.9, 0.97, 1.0):
            ens.append(HedgeEnsemble([drift, rls], eta=eta, gamma=gamma, shared=True,
                                     name=f"hedge eta={eta} gamma={gamma}"))
    sets = {
        "{sdm, rls}": [sdm, rls],
        "{drift_bc, rls}": [drift_bc, rls],
        "{drift, rls}": [drift, rls],
        "{sdm, drift, rls}": [sdm, drift, rls],
        "{sdm, drift_bc, rls}": [sdm, drift_bc, rls],
        "{sdm, static, drift_bc, rls}": [sdm, static, drift_bc, rls],
    }
    for label, m in sets.items():
        ens.append(HedgeEnsemble(m, eta=2.0, gamma=0.97, shared=True, name=f"members {label}"))
    return members + ens


def lag364_block():
    # the yearly lag carries a shock forward by one year (see README)
    return [
        ModelStrategy(GBMForecaster(), name="gbm_drift", retrain="drift"),
        ModelStrategy(GBMForecaster(drop=("lag_364",)), name="gbm_drift, no lag_364", retrain="drift"),
        ModelStrategy(GBMForecaster(), name="gbm_periodic", retrain="periodic"),
        ModelStrategy(GBMForecaster(drop=("lag_364",)), name="gbm_periodic, no lag_364", retrain="periodic"),
    ]


BLOCKS = {"target": target_block, "cost": cost_block, "rls": rls_block, "ensemble": ensemble_block,
          "lag364": lag364_block}


def main():
    which = sys.argv[1:] or list(BLOCKS)
    for name in which:
        rows = []
        for seed in SEEDS:
            df = simulate(SimConfig(seed=seed)).sales.assign(open=1)
            print(f"[{name}] seed {seed}", flush=True)
            table, _ = evaluate(df, H, TEST_START, strategies=BLOCKS[name]())
            rows.append(table.reset_index().assign(seed=seed))
        t = pd.concat(rows)
        t.to_csv(OUT / f"ablation_{name}_runs.csv", index=False)
        s = t.groupby("model", sort=False).agg(WAPE=("WAPE", "mean"), WAPE_std=("WAPE", "std"),
                                                MASE=("MASE", "mean"), retrains=("retrains", "mean"),
                                                seconds=("seconds", "mean"))
        s.round(4).to_csv(OUT / f"ablation_{name}.csv")
        print(s.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
