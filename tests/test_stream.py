import numpy as np
import pandas as pd
import pytest

from adf.data.simulate import SimConfig, simulate
from adf.experiment import default_strategies, evaluate
from adf.features import build_features
from adf.models.online import OnlineRLS
from adf.stream import HedgeEnsemble, ModelStrategy, Strategy, run_stream


@pytest.fixture(scope="module")
def sim():
    return simulate(SimConfig(n_stores=6, n_days=520, burn_in=300, seed=7))


class Spy(Strategy):
    """Records what it is shown so we can check the clock."""

    name = "spy"

    def start(self, feat, first_target, horizon):
        super().start(feat, first_target, horizon)
        self.seen = []

    def predict(self, t, rows):
        assert (rows["date"] == t).all()
        self.seen.append(("predict", t))
        return self._remember(t, rows["roll_mean_28"].to_numpy())

    def observe(self, r, rows):
        self.seen.append(("observe", r))


def test_no_lookahead(sim):
    h = 7
    feat = build_features(sim.sales, h)
    spy = Spy()
    run_stream(feat, [spy], h, "2021-11-01")
    latest = None
    for kind, d in spy.seen:
        if kind == "observe":
            latest = d
        else:  # when forecasting t we must not have seen anything after t - h
            assert latest is None or latest <= d - pd.Timedelta(days=h)


def test_end_to_end_small(sim):
    table, res = evaluate(sim.sales.assign(open=1), 7, "2021-11-01")
    assert set(table.index) == {s.name for s in default_strategies(7)}
    assert res.frame.shape[0] == 6 * (520 - 304)
    assert np.isfinite(res.frame.drop(columns=["store", "date"]).to_numpy(dtype=float)).all()
    # the learned models should beat seasonal naive even on a short run
    assert table.loc["gbm_static", "WAPE"] < table.loc["seasonal_naive", "WAPE"]
    assert table.loc["gbm_static", "retrains"] == 0
    assert table.loc["gbm_periodic", "retrains"] > 0


def test_hedge_weights_follow_better_member(sim):
    h = 7
    feat = build_features(sim.sales, h)

    class Const(Strategy):
        def __init__(self, name, offset):
            super().__init__()
            self.name, self.offset = name, offset

        def predict(self, t, rows):
            return self._remember(t, rows["y"].fillna(0).to_numpy() + self.offset)

    good, bad = Const("good", 0.01), Const("bad", 0.5)
    ens = HedgeEnsemble([good, bad], eta=2.0, gamma=0.97)
    run_stream(feat, [ens], h, "2021-11-01")
    assert ens.weights()[:, 0].min() > 0.95


def test_rls_recovers_coefficients():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=400)
    rows = pd.DataFrame({"store": 0, "date": dates, "dow": dates.dayofweek,
                         "promo": rng.integers(0, 2, 400), "holiday": 0, "promo_next": 0,
                         "holiday_prev": 0, "holiday_next": 0, "roll_mean_28": 8.0,
                         "same_dow_mean": 8.0, "lag_7": 8.0})
    rows["y"] = 8.0 + 0.3 * rows["promo"] + rng.normal(0, 0.01, 400)
    m = OnlineRLS(7, lam=0.995).fit(rows)
    # promo coefficient sits at column 7 after the Sunday dummy is dropped
    assert abs(m.W[0, 7] - 0.3) < 0.02


def test_periodic_retrain_count(sim):
    h = 7
    feat = build_features(sim.sales, h)
    from adf.models.baselines import SeasonalNaive

    s = ModelStrategy(SeasonalNaive(h), retrain="periodic", every=30)
    run_stream(feat, [s], h, "2021-11-01")
    n_days = 520 - 304
    assert s.n_retrains == pytest.approx((n_days - h) / 30, abs=1)


def test_closed_days_are_handled(sim):
    """Rossmann-style data: Sundays closed with zero sales."""
    df = sim.sales.assign(open=1)
    sunday = df["date"].dt.dayofweek == 6
    df.loc[sunday, ["open", "sales"]] = [0, 0]
    table, res = evaluate(df, 7, "2021-11-01")
    assert np.isfinite(table["WAPE"]).all()
    # closed days are not scored, so they must not hurt the numbers
    assert table.loc["gbm_static", "WAPE"] < 0.3
