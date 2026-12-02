"""Offline checks of the acceptance-test statistics."""

import numpy as np
import pandas as pd

from ripple.models import product_tests as pt
from ripple.risk import bands
from ripple.risk import forecast as risk


def test_kupiec_and_christoffersen():
    assert pt.kupiec(50, 1000, 0.05) > 0.9  # exactly nominal
    assert pt.kupiec(100, 1000, 0.05) < 1e-6  # double the nominal rate
    rng = np.random.default_rng(0)
    iid = rng.random(2000) < 0.1
    clustered = np.repeat(rng.random(200) < 0.1, 10)  # exceedances come in runs
    assert pt.christoffersen(iid) > 0.01 and pt.christoffersen(clustered) < 1e-6


def test_probability_metrics_on_a_calibrated_forecast():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.3, 200_000)
    y = (rng.random(p.size) < p).astype(float)
    e, _ = pt.ece(p, y)
    a, s = pt.calibration_line(p, y)
    assert e < 0.005 and abs(a) < 0.1 and abs(s - 1) < 0.05


def test_ahead_and_swing_windows():
    N = np.zeros((8, 1))
    N[4, 0] = 1
    y, ok = pt.ahead(N, np.ones((8, 1), bool), h=3)
    assert list(y[:6, 0]) == [0, 0, 1, 1, 1, 0] and not ok[6:].any()


def test_money_bands_cover_a_known_distribution():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2015-01-01", periods=2600)
    r = pd.DataFrame(rng.standard_t(5, (2600, 30)) * 0.01, index=idx)
    q = pt.walk_quantiles(bands.standardised(r))
    hits = pt.band_hits(r, q, "2019-01-01")
    rate = {k: float(np.nanmean(v.to_numpy())) for k, v in hits.items()}
    assert abs(rate["typical week"] - 0.3173) < 0.03 and abs(rate["bad week"] - 0.05) < 0.015
    f = bands.figures(1000.0, 0.01, {"q68": 1.0, "q05": -1.6})
    assert round(f["typical"], 2) == 22.36 and round(f["bad_week"], 2) == 35.78


def test_mean_field_5d_exceeds_no_new_shocks():
    E = {"self": np.zeros((1, 2)), "mkt": np.zeros((1, 2))}
    mu = np.array([0.05, 0.05])
    p = risk.project_5d(E, 1.0, mu, np.array([0.5, 0.5]), np.array([0.5, 0.5]), ["self", "mkt"], {})
    assert (p > -np.expm1(-5 * mu)).all()  # expected new shocks excite later days
