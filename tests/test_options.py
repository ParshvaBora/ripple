"""Offline tests for the options volatility-trade study (synthetic option chains)."""

import numpy as np
import pandas as pd
import pytest

from ripple.studies import options


def _chain(date, rows):
    df = pd.DataFrame(rows, columns=options.COLS)
    df["expiry"] = pd.to_datetime(df["expiry"])
    df.attrs["date"] = pd.Timestamp(date)
    return df


def test_implied_vol_recovers_the_input_volatility():
    S, K, T, sig = 100.0, 100.0, 30 / 365, 0.35
    price = options.straddle_price(S, K, T, sig)
    # split into call/put consistent with parity so S can be backed out
    from math import exp

    put = (price - (S - K * exp(-options.R * T))) / 2
    call = price - put
    assert options.implied_vol(price, call, put, K, T) == pytest.approx(sig, rel=1e-4)


def test_atm_picks_nearest_expiry_after_exit_and_closest_call_put():
    d1 = _chain(
        "2025-01-02",
        [
            ["ABC", "2025-01-09", 100, "CE", 5, 5.0, 5.0, 10],  # expires before exit: skipped
            ["ABC", "2025-01-09", 100, "PE", 5, 5.0, 5.0, 10],
            ["ABC", "2025-01-30", 95, "CE", 9, 9.0, 9.0, 10],
            ["ABC", "2025-01-30", 95, "PE", 3, 3.0, 3.0, 10],
            ["ABC", "2025-01-30", 100, "CE", 6, 6.0, 6.0, 10],
            ["ABC", "2025-01-30", 100, "PE", 5.5, 5.5, 5.5, 10],
            ["ABC", "2025-01-30", 105, "CE", 3, 3.0, 3.0, 0],  # call did not trade: skipped
            ["ABC", "2025-01-30", 105, "PE", 8, 8.0, 8.0, 10],
        ],
    )
    expiry, K, call, put = options.atm(d1, "ABC", after=pd.Timestamp("2025-01-09"))[:4]
    assert expiry == pd.Timestamp("2025-01-30") and K == 100 and (call, put) == (6.0, 5.5)


def test_straddle_return_uses_settlement_when_exit_did_not_trade():
    d1 = _chain(
        "2025-01-02",
        [
            ["ABC", "2025-01-30", 100, "CE", 6, 6.0, 6.0, 10],
            ["ABC", "2025-01-30", 100, "PE", 4, 4.0, 4.0, 10],
        ],
    )
    d5 = _chain(
        "2025-01-09",
        [
            ["ABC", "2025-01-30", 100, "CE", 0, 9.0, 8.0, 0],
            ["ABC", "2025-01-30", 100, "PE", 3, 3.0, 3.0, 5],
        ],
    )
    t = options.straddle_trade(d1, d5, "ABC")
    assert t["ret"] == pytest.approx((8.0 + 3.0) / 10.0 - 1) and t["exit_traded"] is False
    assert options.straddle_trade(d1, d5, "XYZ") is None


def test_summary_relative_value_subtracts_both_legs_costs():
    df = pd.DataFrame(
        {
            "event_id": [0, 1, 2, 3],
            "pos": [1, 2, 3, 4],
            "linked_ret": [0.10, 0.12, 0.08, 0.10],
            "control_ret": [0.0, 0.02, -0.02, 0.0],
            "linked_ret_open": np.nan,
            "control_ret_open": np.nan,
            "linked_iv_d1": np.nan,
            "linked_iv_dm1": np.nan,
            "control_iv_d1": np.nan,
            "control_iv_dm1": np.nan,
        }
    )
    s = options.summarise(df, costs=(0.02,)).set_index("test")
    rv = s.loc["relative value (long linked, short control), net", "mean"]
    assert rv == pytest.approx(0.10 - 0.08)  # gross 10% minus 2 straddles x 4% round trip
