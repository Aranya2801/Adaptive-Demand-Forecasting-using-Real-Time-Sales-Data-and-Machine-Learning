import numpy as np

from adf.drift import ADWINLite, PageHinkley


def test_page_hinkley_detects_mean_increase():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0.1, 0.05, 300), rng.normal(0.4, 0.05, 100)]
    ph = PageHinkley(1, delta=0.01, threshold=1.0)
    alarms = [i for i, v in enumerate(x) if ph.update([v])[0]]
    assert alarms, "no alarm"
    assert 300 <= alarms[0] < 315


def test_page_hinkley_quiet_on_stationary_input():
    rng = np.random.default_rng(1)
    ph = PageHinkley(20, delta=0.01, threshold=1.5)
    n_alarms = sum(ph.update(np.abs(rng.normal(0, 0.12, 20))).sum() for _ in range(700))
    # 20 streams x 700 days; a few false alarms are fine, dozens are not
    assert n_alarms <= 3


def test_page_hinkley_ignores_decrease():
    ph = PageHinkley(1, delta=0.01, threshold=1.0)
    x = np.r_[np.full(200, 0.5), np.full(200, 0.1)]
    assert not any(ph.update([v])[0] for v in x)


def test_page_hinkley_skips_nan():
    ph = PageHinkley(2, min_samples=1, threshold=0.1)
    ph.update([np.nan, 1.0])
    assert ph.n.tolist() == [0, 1]


def test_adwin_detects_shift():
    # the ADWIN bound assumes values in [0, 1] and is conservative, so it
    # needs a clear jump before it reacts
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0.1, 0.05, 200), rng.normal(0.5, 0.05, 100)]
    ad = ADWINLite()
    alarms = [i for i, v in enumerate(x) if ad.update(v)]
    assert alarms and 200 <= alarms[0] < 260


def test_adwin_quiet_on_stationary_input():
    rng = np.random.default_rng(3)
    ad = ADWINLite()
    assert not any(ad.update(v) for v in np.abs(rng.normal(0, 0.12, 600)))
