"""Synthetic multi-store daily sales with known regime changes.

Why a simulator: public retail datasets (Rossmann, M5, Favorita) have drift in
them, but nobody tells you where it is. To measure how fast a forecaster
recovers after a break you need to know the break dates, so the main benchmark
runs on data where we planted them ourselves. The same pipeline runs on
Rossmann through adf.data.loaders.

Sales for store s on day t:

    y = level_s(t) * weekly_s(dow, t) * yearly(t) * promo_lift_s(t)^promo
        * holiday_factor * lognormal noise

Events planted per run (dates are returned so we can score recovery):
  - level shifts: a subset of stores lose or gain 20-40% overnight
    (new competitor next door, a renovation, a road closure...)
  - weekly pattern drift: weekend share slowly grows for some stores
  - promo response change: promotions stop working as well
  - one global shock: every store drops ~35% and recovers over ~10 weeks
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SimConfig:
    n_stores: int = 40
    start: str = "2021-01-01"
    n_days: int = 1095  # three years
    noise_sigma: float = 0.12
    promo_rate: float = 0.18
    frac_level_shift: float = 0.35
    frac_weekly_drift: float = 0.25
    frac_promo_change: float = 0.25
    global_shock: bool = True
    # events are only placed after this many days so the first training
    # window is clean
    burn_in: int = 365
    seed: int = 0


@dataclass
class SimResult:
    sales: pd.DataFrame  # long format: store, date, sales, promo, holiday, expected
    events: pd.DataFrame  # store (or -1 for all), date, kind, size
    config: SimConfig = field(repr=False)


def _holidays(dates: pd.DatetimeIndex) -> np.ndarray:
    """A handful of fixed-date holidays plus the run-up to Christmas."""
    md = dates.strftime("%m-%d")
    hol = np.isin(md, ["01-01", "01-26", "05-01", "08-15", "10-02", "12-25", "12-31"])
    return hol.astype(np.int8)


def _xmas_bump(dates: pd.DatetimeIndex) -> np.ndarray:
    # ramps from 1.0 on Dec 1 to ~1.45 on Dec 23
    bump = np.ones(len(dates))
    dec = dates.month == 12
    d = dates.day.values
    bump[dec & (d <= 23)] = 1.0 + 0.02 * d[dec & (d <= 23)]
    return bump


def simulate(cfg: SimConfig | None = None) -> SimResult:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_days, freq="D")
    T, S = cfg.n_days, cfg.n_stores
    t = np.arange(T)
    dow = dates.dayofweek.values
    doy = dates.dayofyear.values

    # store-level parameters
    base = rng.lognormal(mean=np.log(5000), sigma=0.5, size=S)
    growth = rng.normal(0.04, 0.05, size=S)  # yearly trend
    weekly = np.ones((S, 7))
    weekly[:, :5] = rng.normal(1.0, 0.05, size=(S, 5))
    weekly[:, 5] = rng.normal(1.25, 0.08, size=S)
    weekly[:, 6] = rng.normal(0.80, 0.10, size=S)
    weekly /= weekly.mean(axis=1, keepdims=True)
    promo_lift = rng.uniform(1.25, 1.6, size=S)
    yearly_amp = rng.uniform(0.05, 0.15, size=S)
    yearly_phase = rng.uniform(0, 2 * np.pi, size=S)

    level = base[:, None] * (1 + growth[:, None]) ** (t[None, :] / 365.0)
    yearly = 1 + yearly_amp[:, None] * np.sin(2 * np.pi * doy[None, :] / 365.25 + yearly_phase[:, None])
    wk = weekly[:, dow]  # (S, T)
    lift = np.tile(promo_lift[:, None], (1, T))

    events = []
    lo = cfg.burn_in
    hi = T - 60
    if hi - lo < 140:
        raise ValueError("need at least burn_in + 200 days to place the drift events")

    # abrupt level shifts
    for s in rng.choice(S, int(cfg.frac_level_shift * S), replace=False):
        d0 = int(rng.integers(lo, hi))
        size = rng.choice([-1, 1], p=[0.7, 0.3]) * rng.uniform(0.2, 0.4)
        level[s, d0:] *= 1 + size
        events.append((s, dates[d0], "level_shift", size))

    # weekend share drifts up over ~120 days
    for s in rng.choice(S, int(cfg.frac_weekly_drift * S), replace=False):
        d0 = int(rng.integers(lo, hi - 120))
        ramp = np.clip((t - d0) / 120.0, 0, 1)
        target = weekly[s].copy()
        target[5:] *= 1.35
        target[:5] *= 0.9
        target /= target.mean()
        wk[s] = (1 - ramp) * weekly[s, dow] + ramp * target[dow]
        events.append((s, dates[d0], "weekly_drift", 0.35))

    # promotions lose most of their effect
    for s in rng.choice(S, int(cfg.frac_promo_change * S), replace=False):
        d0 = int(rng.integers(lo, hi))
        new_lift = 1 + (promo_lift[s] - 1) * rng.uniform(0.1, 0.4)
        lift[s, d0:] = new_lift
        events.append((s, dates[d0], "promo_change", new_lift - promo_lift[s]))

    shock = np.ones(T)
    if cfg.global_shock:
        d0 = int(rng.integers(lo + 60, hi - 70))
        # sharp drop, then roughly exponential recovery (time constant ~25 days)
        k = np.clip(t - d0, 0, None)
        shock = np.where(t >= d0, 1 - 0.35 * np.exp(-k / 25.0), 1.0)
        events.append((-1, dates[d0], "global_shock", -0.35))

    promo = (rng.random((S, T)) < cfg.promo_rate).astype(np.int8)
    hol = _holidays(dates)
    hol_factor = np.where(hol == 1, 0.55, 1.0) * _xmas_bump(dates)

    mu = level * wk * yearly * np.where(promo == 1, lift, 1.0) * hol_factor[None, :] * shock[None, :]
    noise = rng.lognormal(mean=-0.5 * cfg.noise_sigma**2, sigma=cfg.noise_sigma, size=(S, T))
    y = np.round(mu * noise).clip(min=0)

    df = pd.DataFrame(
        {
            "store": np.repeat(np.arange(S), T),
            "date": np.tile(dates, S),
            "sales": y.ravel(),
            "promo": promo.ravel(),
            "holiday": np.tile(hol, S),
            # noise-free expected sales; only used to score an oracle forecast
            "expected": mu.ravel(),
        }
    )
    ev = pd.DataFrame(events, columns=["store", "date", "kind", "size"])
    ev = ev.sort_values("date").reset_index(drop=True)
    return SimResult(sales=df, events=ev, config=cfg)
