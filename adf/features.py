"""Feature construction for h-day-ahead forecasting.

Everything is computed on log1p(sales). Any feature built from past sales is
shifted by at least `horizon` days, so the row for day t only uses sales known
at t - horizon. That is what lets us build the whole matrix once up front and
still replay the test period day by day without leaking the future.
tests/test_features.py checks this by changing future values and making sure
the earlier rows do not move.

Promo, holiday and open flags are treated as known in advance (stores plan
promotions weeks ahead; Rossmann gives them in the test file too).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def lag_set(horizon: int) -> list[int]:
    lags = {horizon, 7, 14, 21, 28, 364}
    # same weekday as the target, as close as allowed
    lags.add(7 * int(np.ceil(horizon / 7)))
    return sorted(lag for lag in lags if lag >= horizon)


def build_features(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """df: long format from adf.data. Returns a copy with feature columns added,
    sorted by (store, date). `y` is log1p(sales) with closed days set to NaN.
    """
    if "open" not in df:
        df = df.assign(open=1)
    out = df.sort_values(["store", "date"]).reset_index(drop=True).copy()
    y = np.log1p(out["sales"].astype(float))
    y[out["open"] == 0] = np.nan
    out["y"] = y

    g = out.groupby("store")["y"]
    for lag in lag_set(horizon):
        out[f"lag_{lag}"] = g.shift(lag)

    shifted = g.shift(horizon)
    sg = shifted.groupby(out["store"])
    out["roll_mean_7"] = sg.transform(lambda s: s.rolling(7, min_periods=3).mean())
    out["roll_mean_28"] = sg.transform(lambda s: s.rolling(28, min_periods=10).mean())
    out["roll_std_28"] = sg.transform(lambda s: s.rolling(28, min_periods=10).std())
    out["roll_mean_91"] = sg.transform(lambda s: s.rolling(91, min_periods=30).mean())
    # short vs long level: a cheap "something changed recently" signal
    out["level_gap"] = out["roll_mean_7"] - out["roll_mean_91"]

    # mean of the same weekday over the last 4 allowed weeks
    same_dow = [k for k in (7, 14, 21, 28, 35) if k >= horizon][:4]
    with warnings.catch_warnings():  # all-NaN rows at the start of each store
        warnings.simplefilter("ignore", RuntimeWarning)
        out["same_dow_mean"] = np.nanmean(np.column_stack([g.shift(k) for k in same_dow]), axis=1)

    d = out["date"].dt
    out["dow"] = d.dayofweek.astype("int8")
    out["month"] = d.month.astype("int8")
    doy = d.dayofyear.values
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dom"] = d.day.astype("int8")

    # promo/holiday the day before and after (known in advance)
    for col in ("promo", "holiday"):
        out[f"{col}_prev"] = out.groupby("store")[col].shift(1).fillna(0)
        out[f"{col}_next"] = out.groupby("store")[col].shift(-1).fillna(0)
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    skip = {"date", "sales", "y", "open", "expected"}
    return [c for c in frame.columns if c not in skip]
