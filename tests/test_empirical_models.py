"""Exact step CDF and row-aligned empirical sampling contracts for F04."""

import numpy as np
import pandas as pd
import pytest

from delivery_sim.empirical_models import empirical_cdf, empirical_inverse, joint_row


def test_empirical_cdf_keeps_repeated_values_and_zero_atom():
    table = empirical_cdf([0.0, 0.0, 2.0, 2.0, 5.0])
    assert table.observed_value.tolist() == [0.0, 2.0, 5.0]
    assert table.frequency.tolist() == [2, 2, 1]
    assert table.cumulative_frequency.tolist() == [2, 4, 5]
    assert table.cumulative_probability.tolist() == pytest.approx([0.4, 0.8, 1.0])
    assert table.cumulative_probability.is_monotonic_increasing
    assert table.cumulative_probability.between(0, 1).all()


@pytest.mark.parametrize(
    ("u", "expected"),
    [
        (0.00001, 0.0),
        (0.2, 0.0),
        (0.4, 0.0),
        (0.400001, 2.0),
        (0.8, 2.0),
        (0.800001, 5.0),
        (0.999999, 5.0),
    ],
)
def test_empirical_inverse_is_one_based_ceiling_without_interpolation(u, expected):
    assert empirical_inverse([0.0, 0.0, 2.0, 2.0, 5.0], u) == expected


@pytest.mark.parametrize("u", [0, 1, -0.1, 1.1, np.nan])
def test_empirical_inverse_rejects_nonopen_uniform_inputs(u):
    with pytest.raises(ValueError):
        empirical_inverse([1.0, 2.0], u)


def test_joint_row_preserves_all_three_values_from_same_index():
    pool = pd.DataFrame(
        {
            "pre_carrier_h": [1.0, 10.0, 100.0],
            "transit_h": [2.0, 20.0, 200.0],
            "promised_h": [3.0, 30.0, 300.0],
        }
    )
    assert joint_row(pool, 0.1) == (1.0, 2.0, 3.0)
    assert joint_row(pool, 1 / 3) == (1.0, 2.0, 3.0)
    assert joint_row(pool, 0.5) == (10.0, 20.0, 30.0)
    assert joint_row(pool, 0.999999) == (100.0, 200.0, 300.0)


def test_empirical_functions_reject_empty_or_nonfinite_observations():
    with pytest.raises(ValueError):
        empirical_cdf([])
    with pytest.raises(ValueError):
        empirical_inverse([1.0, np.inf], 0.5)
