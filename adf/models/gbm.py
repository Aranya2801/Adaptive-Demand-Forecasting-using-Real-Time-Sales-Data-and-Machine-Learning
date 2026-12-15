"""Global LightGBM model across all stores."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from adf.features import feature_columns

DEFAULT_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.07,
    max_bin=127,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=2,
)


class GBMForecaster:
    """target="raw": learn log(sales) directly (default).

    target="level": learn log(sales) minus the 28-day rolling level and add the
    level back afterwards. The idea was that the trees would then only learn
    shape (weekday, promo, season) and follow level shifts for free. In the
    ablation it barely matters: rolling means are already features, so the
    raw model can use them too. Kept as an option.

    half_life: if set, training rows are weighted by 0.5 ** (age / half_life)
    so the newest data counts most.

    drop: feature columns to leave out (used in the ablations).
    """

    def __init__(self, target: str = "raw", half_life: float | None = None, params: dict | None = None,
                 name: str = "gbm", drop: tuple = ()):
        assert target in ("level", "raw")
        self.target = target
        self.half_life = half_life
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.name = name
        self.drop = set(drop)
        self.model = None
        self.cols = None
        self.n_fits = 0

    def _target(self, frame):
        y = frame["y"].to_numpy(dtype=float)
        if self.target == "level":
            y = y - frame["roll_mean_28"].to_numpy(dtype=float)
        return y

    def fit(self, frame: pd.DataFrame):
        self.cols = [c for c in feature_columns(frame) if c not in self.drop]
        y = self._target(frame)
        ok = ~np.isnan(y)
        X = frame.loc[ok, self.cols]
        w = None
        if self.half_life:
            age = (frame["date"].max() - frame.loc[ok, "date"]).dt.days.to_numpy()
            w = 0.5 ** (age / self.half_life)
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X, y[ok], sample_weight=w, categorical_feature=["store"])
        self.n_fits += 1
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.model.predict(rows[self.cols])
        if self.target == "level":
            p = p + rows["roll_mean_28"].to_numpy(dtype=float)
        return p
