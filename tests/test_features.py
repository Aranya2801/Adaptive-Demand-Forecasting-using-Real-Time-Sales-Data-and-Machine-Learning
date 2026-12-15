import numpy as np
import pandas as pd
import pytest

from adf.data.simulate import SimConfig, simulate
from adf.features import build_features, feature_columns, lag_set


@pytest.fixture(scope="module")
def small():
    return simulate(SimConfig(n_stores=4, n_days=500, burn_in=200, seed=3)).sales


def test_lags_respect_horizon():
    for h in (1, 7, 14, 30):
        assert min(lag_set(h)) >= h


@pytest.mark.parametrize("h", [1, 7, 14])
def test_no_future_leak(small, h):
    """Changing sales on day d must not change any feature before d + h."""
    d = small["date"].unique()[300]
    base = build_features(small, h)
    changed = small.copy()
    changed.loc[changed["date"] >= d, "sales"] *= 5
    new = build_features(changed, h)
    cols = [c for c in feature_columns(base) if c != "store"]
    before = base["date"] < d + pd.Timedelta(days=h)
    pd.testing.assert_frame_equal(base.loc[before, cols], new.loc[before, cols])
    # and something after it does change, otherwise the test proves nothing
    after_old = base.loc[~before, "roll_mean_28"].fillna(0)
    after_new = new.loc[~before, "roll_mean_28"].fillna(0)
    assert not np.allclose(after_old, after_new)


def test_expected_column_not_a_feature(small):
    f = build_features(small, 7)
    assert "expected" not in feature_columns(f)
    assert "y" not in feature_columns(f)


def test_closed_days_are_missing_target():
    df = simulate(SimConfig(n_stores=2, n_days=500, burn_in=200)).sales
    df["open"] = 1
    df.loc[df["date"].dt.dayofweek == 6, ["open", "sales"]] = [0, 0]
    f = build_features(df, 7)
    assert f.loc[f["open"] == 0, "y"].isna().all()
