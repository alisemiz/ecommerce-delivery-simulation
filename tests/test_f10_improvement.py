"""Exercise the frozen F10I sampling contract with synthetic histories."""

import numpy as np
import pandas as pd
import pytest

from delivery_sim.improvement import (
    MODULUS,
    available,
    ecdf_distance,
    sample_joint,
    states,
    statistics,
)


@pytest.fixture
def history():
    """Return distinguishable joint triples in two calendar quarters."""
    return pd.DataFrame({
        "purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-06", "2018-04-02"]),
        "delivery_timestamp": pd.to_datetime(["2018-01-02", "2018-01-07", "2018-04-03"]),
        "pre_carrier_h": [1., 2., 3.], "transit_h": [10., 20., 30.],
        "promised_h": [15., 25., 35.],
    })


@pytest.fixture
def policy():
    """Use a small minimum group size for synthetic cases."""
    return {"minimum_group_size": 2, "half_life_days": 90}


def test_availability_requires_observed_delivery(history):
    assert len(available(history, pd.Timestamp("2018-01-07"))) == 1


def test_lcg_reproducible_and_contiguous():
    assert states(5, 0).tolist()[:2] == [16807, 282475249]
    assert np.array_equal(states(8, 0)[3:], states(5, 3))
    assert np.all((states(20, 120000) > 0) & (states(20, 120000) < MODULUS))


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M3"])
def test_samples_preserve_joint_rows(history, policy, model):
    query = pd.Series(pd.to_datetime(["2018-05-01"]*20))
    sample = sample_joint(model, history, query, states(20, 0),
                          pd.Timestamp("2018-06-01"), policy)
    assert all(tuple(row) in {(1., 10., 15.), (2., 20., 25.), (3., 30., 35.)}
               for row in sample)


def test_quarter_fallback_and_group(history, policy):
    query = pd.Series(pd.to_datetime(["2018-02-01", "2018-05-01"]))
    sample = sample_joint("M1", history, query, np.array([1, MODULUS-1]),
                          pd.Timestamp("2018-06-01"), policy)
    assert sample[0, 0] == 1
    assert sample[1, 0] == 3


def test_weekday_fallback(history, policy):
    query = pd.Series(pd.to_datetime(["2018-05-05"]))
    sample = sample_joint("M2", history, query, np.array([MODULUS-1]),
                          pd.Timestamp("2018-06-01"), policy)
    assert sample[0, 0] == 3


def test_invalid_uniform_rejected(history, policy):
    query = pd.Series(pd.to_datetime(["2018-05-01"]))
    with pytest.raises(ValueError):
        sample_joint("M0", history, query, np.array([MODULUS]),
                     pd.Timestamp("2018-06-01"), policy)


def test_weighted_future_rejected(history, policy):
    query = pd.Series(pd.to_datetime(["2018-05-01"]))
    with pytest.raises(ValueError):
        sample_joint("M3", history, query, np.array([1]), pd.Timestamp("2018-02-01"), policy)


def test_sla_equality_has_zero_lateness():
    result = statistics(np.array([[1., 2., 3.], [1., 1., 3.], [2., 2., 3.]]))
    assert result["on_time_rate"] == pytest.approx(1/3)
    assert result["mean_late_h"] == pytest.approx(1/3)


def test_ecdf_distance_handles_ties():
    assert ecdf_distance(np.array([1, 1, 2]), np.array([1, 1, 2])) == 0
    assert ecdf_distance(np.array([1, 1]), np.array([2, 2])) == 1
