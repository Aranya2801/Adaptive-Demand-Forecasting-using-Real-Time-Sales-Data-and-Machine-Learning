"""The strategy line-up used in the benchmark, kept in one place so scripts and
tests build exactly the same thing."""

from __future__ import annotations

import pandas as pd

from adf.features import build_features
from adf.metrics import mase_scale, summarize
from adf.models.baselines import SameWeekdayMean, SeasonalNaive
from adf.models.gbm import GBMForecaster
from adf.models.online import OnlineRLS
from adf.stream import HedgeEnsemble, ModelStrategy, run_stream


def default_strategies(h: int, cfg: dict | None = None) -> list:
    cfg = cfg or {}
    target = cfg.get("gbm_target", "raw")
    gbm_params = cfg.get("gbm_params")
    ph = dict(ph_delta=cfg.get("ph_delta", 0.01), ph_threshold=cfg.get("ph_threshold", 1.5))

    naive = ModelStrategy(SeasonalNaive(h))
    sdm = ModelStrategy(SameWeekdayMean())
    static = ModelStrategy(GBMForecaster(target, params=gbm_params), name="gbm_static")
    periodic = ModelStrategy(GBMForecaster(target, params=gbm_params), name="gbm_periodic",
                             retrain="periodic", every=cfg.get("retrain_every", 30))
    drift = ModelStrategy(GBMForecaster(target, params=gbm_params), name="gbm_drift",
                          retrain="drift", **ph)
    drift_bc = ModelStrategy(GBMForecaster(target, params=gbm_params), name="gbm_drift_bc",
                             retrain="drift", bias_alpha=cfg.get("bias_alpha", 0.1), **ph)
    rls = ModelStrategy(OnlineRLS(h, lam=cfg.get("rls_lambda", 0.995)), name="rls_online", online=True)
    # members picked on the validation seeds (scripts/run_ablations.py, "ensemble" block)
    ens = HedgeEnsemble([drift, rls], eta=cfg.get("hedge_eta", 2.0),
                        gamma=cfg.get("hedge_gamma", 0.97), shared=True)
    return [naive, sdm, static, periodic, drift, drift_bc, rls, ens]


def evaluate(df: pd.DataFrame, h: int, test_start, strategies=None, cfg=None, verbose=False):
    feat = build_features(df, horizon=h)
    strategies = strategies or default_strategies(h, cfg)
    res = run_stream(feat, strategies, h, test_start, verbose=verbose)
    train = df[df["date"] < pd.Timestamp(test_start)]
    if "open" not in train:
        train = train.assign(open=1)
    table = summarize(res.frame, [s.name for s in strategies], scale=mase_scale(train))
    table["retrains"] = pd.Series(res.retrains)
    table["seconds"] = pd.Series(res.seconds).round(1)
    return table, res
