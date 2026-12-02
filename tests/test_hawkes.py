"""Offline tests for the typed graph Hawkes model (simulated data)."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from ripple.models import hawkes as hk


def _simulate(n=40, T=1500, a_graph=0.25, seed=0):
    """Firms in pairs; an event at one firm raises its partner's next-days intensity."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n, n))
    for i in range(0, n, 2):
        W[i, i + 1] = W[i + 1, i] = 1.0
    mu, b = np.full(n, 0.02), 0.5
    E = np.zeros(n)
    N = np.zeros((T, n))
    for t in range(1, T):
        E = b * E + (1 - b) * (W @ N[t - 1])
        lam = mu + a_graph * E
        N[t] = rng.random(n) < 1 - np.exp(-lam)
    return N, {"graph": W}


def test_exact_gradient_matches_numerical():
    N, W = _simulate(n=10, T=300)
    X = hk.drivers(N, W)
    m = hk.Hawkes(["self", "mkt", "graph"])
    mu, mask = np.full(10, 0.02), np.ones_like(N, bool)
    th = m.theta + 0.1
    _, g = m.nll(th, X, mu, N, mask)
    num = approx_fprime(th, lambda x: m.nll(x, X, mu, N, mask)[0], 1e-6)
    assert np.allclose(g, num, rtol=1e-3, atol=1e-6)


def test_fit_recovers_graph_excitation_and_beats_no_graph():
    N, W = _simulate()
    valid = np.ones_like(N, bool)
    years = np.repeat(np.arange(2016, 2022), 250)[: len(N)]
    ll_g, _, par = hk.walk_forward(N, valid, years, W, first_year=2020)
    ll_0, _, _ = hk.walk_forward(N, valid, years, {}, first_year=2020)
    assert par["graph_strength"].iloc[-1] == pytest.approx(0.25, rel=0.5)
    assert hk.gain_test(ll_g, ll_0)["gain_per_firm_day"] > 0


def test_supply_chain_direction_goes_to_the_right_layer():
    g = pd.DataFrame(
        {
            "ticker_a": ["S"],
            "ticker_b": ["C"],
            "relation": ["supply_chain"],
            "confidence": ["high"],
            "direction": ["A_to_B"],
        }
    )
    W = hk.layer_matrices(g, ["S", "C"])
    # supplier S's event excites customer C: row C (1), column S (0)
    assert W["supplier_to_customer"][1, 0] == 1.5 and W["supplier_to_customer"][0, 1] == 0
    assert W["customer_to_supplier"][0, 1] == 1.5
