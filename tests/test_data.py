import numpy as np
import pandas as pd

from adf.data.loaders import load_csv, load_rossmann
from adf.data.simulate import SimConfig, simulate
from adf.metrics import mase_scale, smape, summarize, wape


def test_simulator_is_deterministic():
    a = simulate(SimConfig(n_stores=3, n_days=400, burn_in=200, seed=5))
    b = simulate(SimConfig(n_stores=3, n_days=400, burn_in=200, seed=5))
    pd.testing.assert_frame_equal(a.sales, b.sales)


def test_simulator_events_after_burn_in():
    cfg = SimConfig(n_stores=20, n_days=900, burn_in=365, seed=1)
    sim = simulate(cfg)
    first_allowed = pd.Timestamp(cfg.start) + pd.Timedelta(days=cfg.burn_in)
    assert (sim.events["date"] >= first_allowed).all()
    assert (sim.events["kind"] == "global_shock").sum() == 1
    assert len(sim.sales) == 20 * 900
    assert (sim.sales["sales"] >= 0).all()


def test_rossmann_loader(tmp_path):
    dates = pd.date_range("2015-01-01", periods=30)
    rows = []
    for store in (1, 2):
        for d in dates:
            rows.append(dict(Store=store, DayOfWeek=d.dayofweek + 1, Date=d.strftime("%Y-%m-%d"),
                             Sales=0 if d.dayofweek == 6 else 5000, Customers=500,
                             Open=0 if d.dayofweek == 6 else 1, Promo=int(d.day % 3 == 0),
                             StateHoliday="a" if d.day == 6 else "0", SchoolHoliday=0))
    # store 3 has a long gap and should be dropped
    rows += [dict(Store=3, DayOfWeek=1, Date="2015-01-01", Sales=10, Customers=1, Open=1,
                  Promo=0, StateHoliday="0", SchoolHoliday=0)]
    p = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    df = load_rossmann(p)
    assert sorted(df["store"].unique()) == [1, 2]
    assert len(df) == 60
    assert df.loc[df["date"].dt.day == 6, "holiday"].eq(1).all()
    assert df.loc[df["open"] == 0, "sales"].eq(0).all()


def test_generic_csv_aggregates_to_daily(tmp_path):
    p = tmp_path / "tx.csv"
    pd.DataFrame({"ts": ["2024-01-01 09:00", "2024-01-01 15:00", "2024-01-03 10:00"],
                  "shop": ["a", "a", "a"], "amount": [10, 5, 7]}).to_csv(p, index=False)
    df = load_csv(p, date_col="ts", id_col="shop", target_col="amount")
    assert df["sales"].tolist() == [15, 0, 7]
    assert df["open"].tolist() == [1, 0, 1]


def test_metrics():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 180.0])
    assert wape(y, p) == 30 / 300
    assert np.isclose(smape(y, p), np.mean([20 / 210, 40 / 380]))
    res = pd.DataFrame({"store": [0, 0], "sales": y, "open": 1, "m": p})
    t = summarize(res, ["m"])
    assert np.isclose(t.loc["m", "MAE"], 15)


def test_mase_scale_uses_weekly_naive():
    d = pd.date_range("2020-01-01", periods=21)
    df = pd.DataFrame({"store": 0, "date": d, "sales": np.r_[np.full(7, 10.0), np.full(14, 20.0)], "open": 1})
    # |y_t - y_{t-7}| is 10 for the second week, 0 for the third
    assert np.isclose(mase_scale(df).loc[0], 5.0)
