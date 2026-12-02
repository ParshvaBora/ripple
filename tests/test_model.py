"""Offline tests for the P3 model (synthetic data only)."""

import numpy as np
import pandas as pd

from ripple.models import dataset, learn


def test_supply_chain_role_flips_with_direction():
    g = pd.DataFrame(
        {
            "ticker_a": ["A"],
            "ticker_b": ["B"],
            "relation": ["supply_chain"],
            "confidence": ["high"],
            "expected_sign": [1],
            "cosine": [0.5],
            "same_sector": [False],
            "direction": ["A_to_B"],
        }
    )
    d = dataset.directed_candidates(g, {"A", "B"})
    assert dict(zip(d["src"], d["src_supplies"], strict=True)) == {"A": 1, "B": -1}


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    year = rng.choice([2017, 2018, 2019, 2020], n)
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "pos": np.sort(rng.integers(0, 400, n)),
            "date": pd.Timestamp("2020-01-01"),
            "year": year,
            "sign": rng.choice([-1.0, 1.0], n),
            "relation": "peer",
            "linked": 1,
            "llm_sign": 1,
            "x": x,
            "car_h5": rng.normal(size=n),
        }
    )
    df["y"] = (x + rng.normal(size=n) > 0).astype(int)
    return df


CFG = {
    "first_test_year": 2019,
    "logistic_C": 1.0,
    "lightgbm": {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 20},
}


def test_walk_forward_never_sees_the_test_year_or_later():
    df = _toy()
    p1, _ = learn.walk_forward(df, ["x"], CFG, seed=1)
    df2 = df.copy()
    df2.loc[df2["year"] == 2020, "y"] = 1 - df2.loc[df2["year"] == 2020, "y"]  # change the future
    p2, _ = learn.walk_forward(df2, ["x"], CFG, seed=1)
    for col in ("p_logistic", "p_lightgbm"):
        a = p1.loc[p1["year"] == 2019, col].to_numpy()
        b = p2.loc[p2["year"] == 2019, col].to_numpy()
        assert np.allclose(a, b)  # 2019 predictions do not depend on 2020 labels
    assert set(p1["year"]) == {2019, 2020}


def test_models_beat_chance_when_there_is_signal():
    df = _toy(n=6000, seed=2)
    pr, _ = learn.walk_forward(df, ["x"], CFG, seed=1)
    met, _ = learn.evaluate(pr, "car_h5", n_boot=20, rng=np.random.default_rng(0))
    auc = met.set_index("model")["auc"]
    assert auc["logistic"] > 0.6 and auc["lightgbm"] > 0.6
