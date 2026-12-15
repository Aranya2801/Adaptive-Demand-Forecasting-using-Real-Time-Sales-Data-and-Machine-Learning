"""Loaders that turn real datasets into the long format the rest of the code expects.

Every loader returns a DataFrame with columns:
    store (int), date (datetime64), sales (float), promo (0/1), holiday (0/1), open (0/1)

and one row per store per day with no gaps.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["store", "date", "sales", "promo", "holiday", "open"]


def _complete_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex so every store has every date. Missing days count as closed."""
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    idx = pd.MultiIndex.from_product([sorted(df["store"].unique()), dates], names=["store", "date"])
    out = df.set_index(["store", "date"]).reindex(idx).reset_index()
    out["sales"] = out["sales"].fillna(0.0)
    out[["promo", "holiday", "open"]] = out[["promo", "holiday", "open"]].fillna(0).astype("int8")
    return out[COLUMNS]


def load_rossmann(path: str | Path, stores: list[int] | None = None) -> pd.DataFrame:
    """Kaggle 'Rossmann Store Sales' train.csv.

    Get it from https://www.kaggle.com/c/rossmann-store-sales/data (needs a
    Kaggle login, which is why it is not downloaded automatically).
    """
    raw = pd.read_csv(path, dtype={"StateHoliday": str}, parse_dates=["Date"])
    if stores is not None:
        raw = raw[raw["Store"].isin(stores)]
    df = pd.DataFrame(
        {
            "store": raw["Store"].astype(int),
            "date": raw["Date"],
            "sales": raw["Sales"].astype(float),
            "promo": raw["Promo"].astype("int8"),
            "holiday": (raw["StateHoliday"].fillna("0") != "0").astype("int8"),
            "open": raw["Open"].fillna(1).astype("int8"),
        }
    )
    # 180 stores have a six month gap in 2014-2015 (refits). Filling those
    # with zeros is wrong for training, so drop stores with long gaps.
    span = (df["date"].max() - df["date"].min()).days + 1
    counts = df.groupby("store")["date"].nunique()
    keep = counts[counts >= 0.95 * span].index
    return _complete_grid(df[df["store"].isin(keep)])


def load_csv(path: str | Path, date_col="date", id_col="store", target_col="sales") -> pd.DataFrame:
    """Any CSV with a date, a series id and a sales column. promo/holiday/open are optional."""
    raw = pd.read_csv(path, parse_dates=[date_col])
    df = pd.DataFrame(
        {
            "store": pd.factorize(raw[id_col])[0],
            "date": raw[date_col].dt.normalize(),
            "sales": raw[target_col].astype(float),
        }
    )
    for col in ["promo", "holiday", "open"]:
        df[col] = raw[col].astype("int8") if col in raw else (1 if col == "open" else 0)
    # several rows per day (e.g. transactions) -> daily totals
    df = df.groupby(["store", "date"], as_index=False).agg(
        sales=("sales", "sum"), promo=("promo", "max"), holiday=("holiday", "max"), open=("open", "max")
    )
    return _complete_grid(df)
