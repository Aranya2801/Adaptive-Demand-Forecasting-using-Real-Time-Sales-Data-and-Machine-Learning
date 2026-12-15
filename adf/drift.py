"""Drift detectors that run on a stream of forecast errors.

Both detectors look for an increase in the mean of the input. We feed them
absolute log errors, so an alarm means "the model got worse than it used to
be", which is the kind of drift we care about. A change in the input
distribution that the model handles fine should not trigger a retrain.
"""

from __future__ import annotations

import numpy as np


class PageHinkley:
    """Page-Hinkley test (Page 1954; Hinkley 1971), vectorised over K streams.

    m_t = sum_{i<=t} (x_i - mean_i - delta)
    alarm when m_t - min_{i<=t} m_i > threshold

    delta is the size of change we are willing to ignore, threshold controls
    the false alarm rate. Each stream resets after its own alarm.
    """

    def __init__(self, n_streams: int = 1, delta: float = 0.005, threshold: float = 1.0,
                 min_samples: int = 30):
        self.k = n_streams
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self, which=None):
        if which is None:
            which = np.ones(self.k, dtype=bool)
        if not hasattr(self, "n"):
            self.n = np.zeros(self.k)
            self.mean = np.zeros(self.k)
            self.m = np.zeros(self.k)
            self.m_min = np.zeros(self.k)
        self.n[which] = 0
        self.mean[which] = 0
        self.m[which] = 0
        self.m_min[which] = 0

    def update(self, x) -> np.ndarray:
        """x: array of length n_streams (NaN = no observation). Returns alarms."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        ok = ~np.isnan(x)
        self.n[ok] += 1
        self.mean[ok] += (x[ok] - self.mean[ok]) / self.n[ok]
        self.m[ok] += x[ok] - self.mean[ok] - self.delta
        self.m_min = np.minimum(self.m_min, self.m)
        alarm = ok & (self.n >= self.min_samples) & (self.m - self.m_min > self.threshold)
        if alarm.any():
            self.reset(alarm)
        return alarm


class ADWINLite:
    """Simplified ADWIN (Bifet & Gavalda 2007) for a single stream.

    Keeps the last `max_window` values and checks every split point for a
    difference in means larger than the Hoeffding-style bound eps_cut. When
    one is found the older part is dropped. The real ADWIN uses exponential
    histograms to stay O(log W); with W <= 400 the plain version is fine.
    Only increases in the mean count as drift here.
    """

    def __init__(self, delta: float = 0.002, max_window: int = 400, min_split: int = 14):
        self.delta = delta
        self.max_window = max_window
        self.min_split = min_split
        self.buf: list[float] = []

    def update(self, x: float) -> bool:
        if np.isnan(x):
            return False
        self.buf.append(float(x))
        if len(self.buf) > self.max_window:
            self.buf.pop(0)
        w = np.asarray(self.buf)
        n = len(w)
        if n < 2 * self.min_split:
            return False
        csum = np.cumsum(w)
        var = w.var() + 1e-12
        for cut in range(self.min_split, n - self.min_split + 1):
            n0, n1 = cut, n - cut
            mu0 = csum[cut - 1] / n0
            mu1 = (csum[-1] - csum[cut - 1]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            dd = self.delta / n
            eps = np.sqrt(2.0 / m * var * np.log(2.0 / dd)) + 2.0 / (3.0 * m) * np.log(2.0 / dd)
            if mu1 - mu0 > eps:
                self.buf = self.buf[cut:]
                return True
        return False
