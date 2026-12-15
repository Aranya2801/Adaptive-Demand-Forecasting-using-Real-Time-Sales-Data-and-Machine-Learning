"""Day-by-day replay of the sales stream (prequential, test-then-train).

Clock: on day r we have seen sales up to and including r and we issue the
forecast for r + h. In the loop we walk over target days t; at each step
day r = t - h has just been revealed, so strategies first get to look at it
(update online models, score their old forecast for r, maybe retrain) and
then forecast t. Nothing a strategy sees in observe() is newer than r.

A strategy implements:
    start(feat, first_target)  initial fit on rows with date <= first_target - h
    predict(t, rows)           log-scale forecasts for target day t
    observe(r, rows)           day r revealed (y in rows is now known)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from adf.drift import PageHinkley


class Strategy:
    name = "strategy"

    def __init__(self):
        self.preds: dict = {}  # date -> log forecasts (store order of that day)
        self.n_retrains = 0
        self.retrain_dates: list = []

    def start(self, feat, first_target, horizon):
        self.feat, self.h = feat, horizon

    def predict(self, t, rows) -> np.ndarray:
        raise NotImplementedError

    def observe(self, r, rows):
        pass

    def _remember(self, t, p):
        self.preds[t] = p
        return p


class ModelStrategy(Strategy):
    """Wraps one forecaster with an update policy.

    retrain: None (fit once), "periodic" (every `every` days) or "drift"
             (when Page-Hinkley alarms on the per-store absolute log error).
    window:  days of history used for each (re)fit.
    bias_alpha: if set, add an exponentially weighted mean of each store's
             recent residuals to the forecast (online bias correction).
    online:  call model.update() every day (for RLS).
    """

    def __init__(self, model, name=None, retrain=None, every=30, window=730,
                 bias_alpha=None, online=False, ph_delta=0.01, ph_threshold=1.5,
                 min_alarm_stores=2, alarm_memory=14, cooldown=21):
        super().__init__()
        self.model = model
        self.name = name or model.name
        self.retrain = retrain
        self.every = every
        self.window = window
        self.bias_alpha = bias_alpha
        self.online = online
        self.ph_args = dict(delta=ph_delta, threshold=ph_threshold)
        self.min_alarm_stores = min_alarm_stores
        self.alarm_memory = alarm_memory
        self.cooldown = cooldown
        self.base_preds: dict = {}

    def _train_rows(self, until):
        lo = until - pd.Timedelta(days=self.window)
        f = self.feat
        return f[(f["date"] <= until) & (f["date"] > lo)]

    def start(self, feat, first_target, horizon):
        super().start(feat, first_target, horizon)
        self.stores = pd.Index(np.sort(feat["store"].unique()))
        cutoff = first_target - pd.Timedelta(days=horizon)
        self.model.fit(self._train_rows(cutoff))
        self.last_fit = cutoff
        self.bias = np.zeros(len(self.stores))
        if self.retrain == "drift":
            self.ph = PageHinkley(len(self.stores), **self.ph_args)
            self.recent_alarms: list[tuple] = []

    def _refit(self, r):
        self.model.fit(self._train_rows(r))
        self.last_fit = r
        self.n_retrains += 1
        self.retrain_dates.append(r)

    def predict(self, t, rows):
        p = self.model.predict(rows)
        self.base_preds[t] = p
        if self.bias_alpha:
            p = p + self.bias[self.stores.get_indexer(rows["store"])]
        return self._remember(t, p)

    def observe(self, r, rows):
        if self.online:
            self.model.update(rows)
        if r not in self.base_preds:
            return
        i = self.stores.get_indexer(rows["store"])
        resid = rows["y"].to_numpy(dtype=float) - self.base_preds[r]
        if self.bias_alpha:
            ok = ~np.isnan(resid)
            a = self.bias_alpha
            self.bias[i[ok]] = (1 - a) * self.bias[i[ok]] + a * resid[ok]

        if self.retrain == "periodic":
            if (r - self.last_fit).days >= self.every:
                self._refit(r)
        elif self.retrain == "drift":
            x = np.full(len(self.stores), np.nan)
            x[i] = np.abs(resid)
            alarms = self.ph.update(x)
            for s in np.flatnonzero(alarms):
                self.recent_alarms.append((r, s))
            keep = r - pd.Timedelta(days=self.alarm_memory)
            self.recent_alarms = [(d, s) for d, s in self.recent_alarms if d > keep]
            n_alarmed = len({s for _, s in self.recent_alarms})
            if n_alarmed >= self.min_alarm_stores and (r - self.last_fit).days >= self.cooldown:
                self._refit(r)
                self.recent_alarms = []
                self.ph.reset()


class HedgeEnsemble(Strategy):
    """Exponentially weighted average forecaster (Hedge) with discounting, run
    separately for every store.

        L_i <- gamma * L_i + loss_i          (loss = |log error|)
        w_i ~ exp(-eta * L_i)

    gamma < 1 lets the weights move back when a member that was bad becomes
    good again (e.g. after a retrain). The weights used for target t only
    include losses up to day t - h.

    shared=True means the members are also in the strategy list passed to
    run_stream (and come before the ensemble), so the runner already updates
    them and the ensemble only reads their forecasts. Saves fitting the
    same models twice.
    """

    def __init__(self, members: list[Strategy], eta=2.0, gamma=0.97, name="adaptive_ensemble",
                 shared=False):
        super().__init__()
        self.members = members
        self.shared = shared
        self.eta = eta
        self.gamma = gamma
        self.name = name
        self.weight_log: dict = {}

    def start(self, feat, first_target, horizon):
        super().start(feat, first_target, horizon)
        self.stores = pd.Index(np.sort(feat["store"].unique()))
        self.L = np.zeros((len(self.stores), len(self.members)))
        if not self.shared:
            for m in self.members:
                m.start(feat, first_target, horizon)

    def weights(self):
        z = -self.eta * (self.L - self.L.min(axis=1, keepdims=True))
        w = np.exp(z)
        return w / w.sum(axis=1, keepdims=True)

    def predict(self, t, rows):
        if self.shared:
            P = np.column_stack([m.preds[t] for m in self.members])
        else:
            P = np.column_stack([m.predict(t, rows) for m in self.members])
        i = self.stores.get_indexer(rows["store"])
        W = self.weights()[i]
        bad = np.isnan(P)
        if bad.any():  # a member with no forecast gets no weight for that row
            W = np.where(bad, 0, W)
            W = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)
            P = np.nan_to_num(P)
        self.weight_log[t] = self.weights().mean(axis=0)
        return self._remember(t, (W * P).sum(axis=1))

    def observe(self, r, rows):
        if not self.shared:
            for m in self.members:
                m.observe(r, rows)
        if r not in self.members[0].preds:
            return
        y = rows["y"].to_numpy(dtype=float)
        loss = np.abs(np.column_stack([m.preds[r] for m in self.members]) - y[:, None])
        i = self.stores.get_indexer(rows["store"])
        ok = ~np.isnan(loss).any(axis=1)
        self.L[i[ok]] = self.gamma * self.L[i[ok]] + loss[ok]

    def retrain_count(self):
        return sum(m.n_retrains for m in self.members)


@dataclass
class RunResult:
    frame: pd.DataFrame  # store, date, sales, open + one column per strategy (sales scale)
    retrains: dict
    seconds: dict
    strategies: list = field(repr=False, default_factory=list)


def run_stream(feat: pd.DataFrame, strategies: list[Strategy], horizon: int,
               test_start: str | pd.Timestamp, verbose: bool = False) -> RunResult:
    feat = feat.sort_values(["date", "store"]).reset_index(drop=True)
    test_start = pd.Timestamp(test_start)
    days = feat["date"].drop_duplicates().sort_values()
    targets = days[days >= test_start].tolist()
    by_day = {d: g for d, g in feat.groupby("date", sort=False)}
    h = pd.Timedelta(days=horizon)

    seconds = {}
    for s in strategies:
        t0 = time.perf_counter()
        s.start(feat, test_start, horizon)
        seconds[s.name] = time.perf_counter() - t0

    for k, t in enumerate(targets):
        if k > 0:
            r = t - h
            rows_r = by_day[r]
            for s in strategies:
                t0 = time.perf_counter()
                s.observe(r, rows_r)
                seconds[s.name] += time.perf_counter() - t0
        rows_t = by_day[t]
        for s in strategies:
            t0 = time.perf_counter()
            s.predict(t, rows_t)
            seconds[s.name] += time.perf_counter() - t0
        if verbose and k % 90 == 0:
            print(f"  {t.date()}  ({k}/{len(targets)})")

    test = feat[feat["date"] >= test_start]
    keep = ["store", "date", "sales", "open"] + (["expected"] if "expected" in test else [])
    out = test[keep].copy()
    for s in strategies:
        p = np.concatenate([s.preds[t] for t in targets])
        out[s.name] = np.clip(np.expm1(p), 0, None)
    return RunResult(
        frame=out.reset_index(drop=True),
        retrains={s.name: (s.retrain_count() if hasattr(s, "retrain_count") else s.n_retrains)
                  for s in strategies},
        seconds=seconds,
        strategies=strategies,
    )
