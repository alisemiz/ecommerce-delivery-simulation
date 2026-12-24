"""Synthetic tests for the declared regional sampling contract."""

import numpy as np
import pandas as pd
import pytest

from delivery_sim import regional_model as regional
from delivery_sim.improvement import COLS, MODULUS, available, sample_joint, settings


@pytest.fixture
def pool():
    """Create two quarters with one sufficiently large regional group."""
    n = 410
    frame = pd.DataFrame(
        {
            "purchase_timestamp": pd.to_datetime(["2017-01-01"] * 210 + ["2017-04-01"] * 200),
            "delivery_timestamp": pd.to_datetime(["2017-01-02"] * 210 + ["2017-04-02"] * 200),
            "customer_state": ["SP"] * 200 + ["RJ"] * 10 + ["SP"] * 200,
        }
    )
    for i, col in enumerate(COLS):
        frame[col] = np.arange(n, dtype=float) + i
    return frame


def test_regional_threshold_and_fallback(pool):
    query = pd.DataFrame(
        {
            "purchase_timestamp": pd.to_datetime(
                ["2017-01-02", "2017-01-02", "2017-07-02", "2017-01-02"]
            ),
            "customer_state": ["SP", "RJ", "SP", "UNKNOWN"],
        }
    )
    draws = np.full(4, MODULUS - 1, dtype=np.int64)
    values, levels = regional.sample("M4", pool, query, draws, 200)
    assert levels.tolist() == ["quarter_state", "quarter", "global", "quarter"]
    assert values[:, 0].tolist() == [199, 209, 409, 209]
    assert np.all(values[:, 1] - values[:, 0] == 1)


@pytest.mark.parametrize("model", ["M0", "M1"])
def test_baselines_match_frozen_sampler(pool, model):
    query = pool.iloc[[0, 210, 409]][["purchase_timestamp", "customer_state"]]
    draws = np.array([1, MODULUS // 2, MODULUS - 1], dtype=np.int64)
    values, _ = regional.sample(model, pool, query, draws, 200)
    expected = sample_joint(
        model, pool, query.purchase_timestamp, draws, pd.Timestamp("2018-01-01"), settings()
    )
    np.testing.assert_array_equal(values, expected)


def test_availability_strict_at_cutoff(pool):
    cutoff = pd.Timestamp("2017-04-02")
    assert len(available(pool, cutoff)) == 210


def test_missing_state_uses_quarter(pool):
    query = pool.iloc[:1][["purchase_timestamp", "customer_state"]].copy()
    query["customer_state"] = "UNKNOWN"
    _, levels = regional.sample("M4", pool, query, np.array([1]), 200)
    assert levels.tolist() == ["quarter"]


@pytest.mark.parametrize("draw", [0, MODULUS, -1])
def test_invalid_lcg_rejected(pool, draw):
    with pytest.raises(ValueError):
        regional.sample("M4", pool, pool.iloc[:1], np.array([draw]), 200)


def test_duplicate_customer_keys_rejected(tmp_path, monkeypatch):
    path = tmp_path / "customers.csv"
    path.write_text("customer_id,customer_state\na,SP\na,RJ\n", encoding="utf-8")
    monkeypatch.setattr(regional, "CUSTOMERS", path)
    with pytest.raises(ValueError, match="duplicate"):
        regional.customer_map()


def test_join_preserves_orders_and_unknown(tmp_path, monkeypatch):
    path = tmp_path / "orders.csv"
    path.write_text("order_id,customer_id\na,x\nb,y\n", encoding="utf-8")
    monkeypatch.setattr(regional, "ORDERS", path)
    frame = pd.DataFrame({"order_id": ["a", "b"]})
    result = regional.attach_states(frame, pd.Series({"x": "SP"}))
    assert result.customer_state.tolist() == ["SP", "UNKNOWN"]
    assert "customer_state" not in frame
