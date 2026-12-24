"""Empirical inverse CDF and F04 joint-row contracts for F06."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from delivery_sim.rng import LCG, M
from delivery_sim.variate_generation import (
    EmpiricalDistribution,
    rank_from_state,
    rank_from_uniform,
    select_joint_row,
    validate_joint_pool,
)

ROOT = Path(__file__).resolve().parents[1]


def _small_cdf() -> pd.DataFrame:
    """Synthetic sorted sample [0, 0, 2, 5], compressed to atom rows."""
    return pd.DataFrame(
        {
            "observed_value": [0.0, 2.0, 5.0],
            "frequency": [2, 1, 1],
            "cumulative_frequency": [2, 3, 4],
            "cumulative_probability": [0.5, 0.75, 1.0],
            "variable": ["gap"] * 3,
        }
    )


def _small_joint() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "joint_row_index_1_based": [1, 2, 3],
            "pre_carrier_h": [3.0, 8.0, 12.0],
            "transit_h": [20.0, 0.0, 5.0],
            "promised_h": [60.0, 40.0, 70.0],
        }
    )


def test_compressed_empirical_inverse_preserves_frequency_and_zero_atom() -> None:
    distribution = EmpiricalDistribution.from_cdf_table(_small_cdf(), "gap")
    assert distribution.n == 4
    assert [distribution.select_rank(rank) for rank in range(1, 5)] == [0, 0, 2, 5]
    assert distribution.select_uniform(0.01) == (1, 0)
    assert distribution.select_uniform(0.5) == (2, 0)
    assert distribution.select_uniform(np.nextafter(0.5, np.inf)) == (3, 2)
    assert distribution.select_uniform(0.75) == (3, 2)
    assert distribution.select_uniform(np.nextafter(1.0, 0.0)) == (4, 5)


@pytest.mark.parametrize(
    ("u", "rank"),
    [
        (0.01, 763),
        (0.25, 19054),
        (0.50, 38107),
        (0.75, 57161),
        (0.99, 75452),
    ],
)
def test_five_fixed_uniform_arrival_reference_ranks(u: float, rank: int) -> None:
    assert rank_from_uniform(76214, u) == rank


@pytest.mark.parametrize(
    ("u", "rank"),
    [
        (0.01, 763),
        (0.25, 19054),
        (0.50, 38108),
        (0.75, 57162),
        (0.99, 75453),
    ],
)
def test_five_fixed_uniform_joint_reference_ranks(u: float, rank: int) -> None:
    assert rank_from_uniform(76215, u) == rank


def test_exact_k_over_n_boundary_and_adjacent_doubles() -> None:
    boundary = 2 / 4
    assert rank_from_uniform(4, np.nextafter(boundary, 0)) == 2
    assert rank_from_uniform(4, boundary) == 2
    assert rank_from_uniform(4, np.nextafter(boundary, 1)) == 3


def test_single_observation_and_all_zero_empirical_distribution() -> None:
    one = pd.DataFrame(
        {
            "observed_value": [7.0],
            "frequency": [1],
            "cumulative_frequency": [1],
            "cumulative_probability": [1.0],
            "variable": ["single"],
        }
    )
    all_zero = one.assign(
        observed_value=[0.0], frequency=[3], cumulative_frequency=[3], variable=["zeros"]
    )
    assert EmpiricalDistribution.from_cdf_table(one, "single").select_uniform(0.99) == (1, 7)
    zero_model = EmpiricalDistribution.from_cdf_table(all_zero, "zeros")
    assert zero_model.n == 3
    assert [zero_model.select_rank(rank) for rank in (1, 2, 3)] == [0, 0, 0]


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("frequency", [2, 0, 1]),
        ("frequency", [2, 1.5, 1]),
        ("cumulative_frequency", [2, 4, 4]),
        ("cumulative_probability", [0.5, 0.6, 1.0]),
        ("observed_value", [0.0, -2.0, 5.0]),
        ("observed_value", [0.0, 5.0, 2.0]),
        ("observed_value", [0.0, math.inf, 5.0]),
    ],
)
def test_invalid_empirical_table_is_rejected(field: str, replacement: list) -> None:
    bad = _small_cdf()
    bad[field] = replacement
    with pytest.raises(ValueError):
        EmpiricalDistribution.from_cdf_table(bad, "gap")


def test_missing_variable_and_schema_are_rejected() -> None:
    with pytest.raises(ValueError):
        EmpiricalDistribution.from_cdf_table(_small_cdf(), "other")
    with pytest.raises(ValueError):
        EmpiricalDistribution.from_cdf_table(_small_cdf().drop(columns="frequency"), "gap")


@pytest.mark.parametrize("u", [0, 1, -0.1, 1.1, math.nan, math.inf, "0.5", True])
def test_invalid_uniform_values_are_rejected(u: object) -> None:
    with pytest.raises(ValueError):
        rank_from_uniform(4, u)


@pytest.mark.parametrize("rank", [0, 5, -1, 1.5, True])
def test_invalid_empirical_ranks_are_rejected(rank: object) -> None:
    distribution = EmpiricalDistribution.from_cdf_table(_small_cdf(), "gap")
    with pytest.raises(ValueError):
        distribution.select_rank(rank)


def test_state_rank_is_exact_and_matches_lcg_uniform_for_first_two_orders() -> None:
    states = [record["state"] for record in LCG().generate_records(8)]
    assert states == [
        16807, 282475249, 1622650073, 984943658,
        1144108930, 470211272, 101027544, 1457850878,
    ]
    assert rank_from_state(76214, states[0], M) == 1
    assert rank_from_state(76214, states[4], M) == 40605
    assert rank_from_state(76215, states[1], M) == 10026
    assert rank_from_state(76215, states[5], M) == 16688
    for state in states:
        for n in (76214, 76215):
            assert rank_from_state(n, state, M) == rank_from_uniform(n, state / M)
    assert 76215 * (M - 1) < 2**53


@pytest.mark.parametrize(
    ("n", "state", "modulus"),
    [(0, 1, M), (1.0, 1, M), (4, 0, M), (4, M, M), (4, -1, M), (4, 1.5, M), (4, 1, 1)],
)
def test_invalid_integer_rank_inputs_are_rejected(
    n: object, state: object, modulus: object
) -> None:
    with pytest.raises(ValueError):
        rank_from_state(n, state, modulus)


def test_joint_pool_selection_preserves_entire_triple() -> None:
    pool = validate_joint_pool(_small_joint())
    assert select_joint_row(pool, 1) == (3.0, 20.0, 60.0)
    assert select_joint_row(pool, 2) == (8.0, 0.0, 40.0)
    assert select_joint_row(pool, 3) == (12.0, 5.0, 70.0)
    with pytest.raises(ValueError):
        select_joint_row(pool, 0)
    with pytest.raises(ValueError):
        select_joint_row(pool, 4)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("joint_row_index_1_based", [0, 2, 3]),
        ("joint_row_index_1_based", [1, 3, 2]),
        ("joint_row_index_1_based", [1, 2, 2]),
        ("pre_carrier_h", [3.0, -1.0, 12.0]),
        ("transit_h", [20.0, math.inf, 5.0]),
    ],
)
def test_invalid_joint_pool_is_rejected(field: str, replacement: list) -> None:
    pool = _small_joint()
    pool[field] = replacement
    with pytest.raises(ValueError):
        validate_joint_pool(pool)


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1] / "outputs/tables/F04_empirical_cdf.csv"
    ).is_file(),
    reason="Özel gerçek veri/üretilmiş kanıt gerekli",
)
def test_actual_f04_compressed_table_matches_expanded_order_statistics() -> None:
    frame = pd.read_csv(ROOT / "outputs/tables/F04_empirical_cdf.csv")
    arrival = EmpiricalDistribution.from_cdf_table(frame, "interarrival_h")
    assert arrival.n == 76214
    assert arrival.values[0] == 0
    assert arrival.frequencies[0] == 420
    for variable in ("pre_carrier_h", "transit_h", "promised_h"):
        model = EmpiricalDistribution.from_cdf_table(frame, variable)
        assert model.n == 76215
        if variable == "transit_h":
            assert model.values[0] == 0
            assert model.frequencies[0] == 5
    expanded = np.repeat(arrival.values, arrival.frequencies)
    for u in (0.01, 0.25, 0.50, 0.75, 0.99):
        rank, value = arrival.select_uniform(u)
        assert value == expanded[rank - 1]
    zero_boundary = 420 / arrival.n
    assert arrival.select_uniform(zero_boundary)[1] == 0
    assert arrival.select_uniform(np.nextafter(zero_boundary, 1))[1] > 0


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1] / "data/processed/F04_joint_service_pool.csv"
    ).is_file(),
    reason="Özel gerçek veri/üretilmiş kanıt gerekli",
)
def test_actual_f04_joint_pool_validates_and_selects_lcg_rows() -> None:
    pool = validate_joint_pool(
        pd.read_csv(ROOT / "data/processed/F04_joint_service_pool.csv")
    )
    assert len(pool) == 76215
    states = [record["state"] for record in LCG().generate_records(8)]
    for state, expected_rank in ((states[1], 10026), (states[5], 16688)):
        rank = rank_from_state(len(pool), state, M)
        assert rank == expected_rank
        selected = select_joint_row(pool, rank)
        assert selected == tuple(pool.iloc[rank - 1][list(pool.columns[1:])].to_numpy())
