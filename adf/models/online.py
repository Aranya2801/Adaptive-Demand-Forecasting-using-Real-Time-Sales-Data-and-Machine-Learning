"""Per-store linear model updated every day with recursive least squares.

Each store gets its own small regression on top of its 28-day level:

    y - level = w . x,   x = [1, weekday dummies, promo, holiday, promo/holiday
                             next/prev, same-weekday deviation, lag deviation]

The forgetting factor lam < 1 discounts old observations geometrically, so
the effective memory is about 1 / (1 - lam) days (lam=0.99 -> ~100 days).
All stores are updated in one vectorised step per day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _design(rows: pd.DataFrame, horizon: int) -> np.ndarray:
    lvl = rows["roll_mean_28"].to_numpy(dtype=float)
    dow = rows["dow"].to_numpy()
    n = len(rows)
    X = np.zeros((n, 15))
    X[:, 0] = 1.0
    X[np.arange(n), 1 + dow] = 1.0  # columns 1..7, drop one below
    X[:, 8] = rows["promo"].to_numpy()
    X[:, 9] = rows["holiday"].to_numpy()
    X[:, 10] = rows["promo_next"].to_numpy()
    X[:, 11] = rows["holiday_prev"].to_numpy()
    X[:, 12] = rows["holiday_next"].to_numpy()
    X[:, 13] = rows["same_dow_mean"].to_numpy(dtype=float) - lvl
    X[:, 14] = rows[f"lag_{horizon}"].to_numpy(dtype=float) - lvl
    X = np.delete(X, 7, axis=1)  # Sunday dummy, collinear with the intercept
    return np.nan_to_num(X)


class OnlineRLS:
    name = "rls_online"

    def __init__(self, horizon: int, lam: float = 0.99, delta: float = 10.0):
        self.h = horizon
        self.lam = lam
        self.delta = delta
        self.W = None  # (n_stores, d)
        self.P = None  # (n_stores, d, d)
        self.store_index = None

    def _idx(self, rows):
        return self.store_index.get_indexer(rows["store"])

    def fit(self, frame: pd.DataFrame):
        stores = np.sort(frame["store"].unique())
        self.store_index = pd.Index(stores)
        d = _design(frame.iloc[:1], self.h).shape[1]
        self.W = np.zeros((len(stores), d))
        self.P = np.tile(np.eye(d) * self.delta, (len(stores), 1, 1))
        # warm start: run the recursion over the training period day by day
        for _, day in frame.groupby("date", sort=True):
            self.update(day)
        return self

    def update(self, rows: pd.DataFrame):
        y = rows["y"].to_numpy(dtype=float) - rows["roll_mean_28"].to_numpy(dtype=float)
        ok = ~np.isnan(y)
        if not ok.any():
            return
        rows, y = rows[ok], y[ok]
        i = self._idx(rows)
        X = _design(rows, self.h)
        P, W = self.P[i], self.W[i]
        Px = np.einsum("nij,nj->ni", P, X)
        denom = self.lam + np.einsum("ni,ni->n", X, Px)
        K = Px / denom[:, None]
        err = y - np.einsum("ni,ni->n", W, X)
        W = W + K * err[:, None]
        P = (P - np.einsum("ni,nj->nij", K, Px)) / self.lam
        # keep P symmetric and bounded; without this it can blow up for
        # stores with long runs of identical inputs
        P = 0.5 * (P + P.transpose(0, 2, 1))
        tr = np.trace(P, axis1=1, axis2=2)
        big = tr > 1e4
        if big.any():
            P[big] *= (1e4 / tr[big])[:, None, None]
        self.P[i], self.W[i] = P, W

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        i = self._idx(rows)
        X = _design(rows, self.h)
        return np.einsum("ni,ni->n", self.W[i], X) + rows["roll_mean_28"].to_numpy(dtype=float)
