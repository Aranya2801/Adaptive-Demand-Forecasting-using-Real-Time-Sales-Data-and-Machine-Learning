import numpy as np
import pandas as pd


class SeasonalNaive:
    """Sales on the same weekday, as recently as the horizon allows."""

    name = "seasonal_naive"

    def __init__(self, horizon: int):
        self.col = f"lag_{7 * int(np.ceil(horizon / 7))}"

    def fit(self, frame: pd.DataFrame):
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        p = rows[self.col].to_numpy(dtype=float)
        # last week's value may be a closed day / missing
        fallback = rows["roll_mean_28"].to_numpy(dtype=float)
        return np.where(np.isnan(p), fallback, p)


class SameWeekdayMean:
    """Mean of the last four same-weekday values. Stronger than seasonal naive
    on noisy series, slower after a level shift."""

    name = "same_dow_mean"

    def fit(self, frame):
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        p = rows["same_dow_mean"].to_numpy(dtype=float)
        return np.where(np.isnan(p), rows["roll_mean_28"].to_numpy(dtype=float), p)
