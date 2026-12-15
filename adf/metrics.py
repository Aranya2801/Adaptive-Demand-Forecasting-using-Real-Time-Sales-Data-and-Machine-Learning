import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y, p):
    """Weighted absolute percentage error: sum|e| / sum y. Same ranking as MAE
    but comparable across datasets; this is the headline metric."""
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)))


def smape(y, p):
    denom = np.abs(y) + np.abs(p)
    ok = denom > 0
    return float(np.mean(2 * np.abs(y - p)[ok] / denom[ok]))


def mase_scale(train: pd.DataFrame) -> pd.Series:
    """Per-store in-sample MAE of the weekly seasonal naive forecast."""
    out = {}
    for store, s in train.groupby("store"):
        v = s.sort_values("date")["sales"].to_numpy(dtype=float)
        if "open" in s:
            v = np.where(s.sort_values("date")["open"].to_numpy() == 1, v, np.nan)
        d = np.abs(v[7:] - v[:-7])
        out[store] = np.nanmean(d)
    return pd.Series(out)


def summarize(res: pd.DataFrame, pred_cols: list[str], scale: pd.Series | None = None) -> pd.DataFrame:
    """res: one row per (store, date) with columns sales, open and one column per model."""
    r = res[res["open"] == 1]
    rows = []
    for c in pred_cols:
        y, p = r["sales"].to_numpy(dtype=float), r[c].to_numpy(dtype=float)
        row = dict(model=c, MAE=mae(y, p), RMSE=rmse(y, p), WAPE=wape(y, p), sMAPE=smape(y, p))
        if scale is not None:
            e = (r["sales"] - r[c]).abs().groupby(r["store"]).mean()
            row["MASE"] = float((e / scale.reindex(e.index)).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
