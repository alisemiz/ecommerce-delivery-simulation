"""Park–Miller LCG reference vectors, state transitions and block contracts."""

import json
import math
from pathlib import Path

import pytest

from delivery_sim.rng import LCG, lcg_step, repeat_block_plan, skip_ahead, validate_params
from delivery_sim.rng_outputs import validate_rng_config

A = 16807
C = 0
M = 2147483647
REFERENCE_STATES = (
    16807,
    282475249,
    1622650073,
    984943658,
    1144108930,
    470211272,
    101027544,
    1457850878,
    1458777923,
    2007237709,
)


@pytest.mark.parametrize("seed", [1, 2, M - 1])
def test_valid_seed_boundaries(seed: int) -> None:
    """Both ends of the documented inclusive seed interval are accepted."""
    validate_params(A, C, M, seed)
    assert 1 <= LCG(seed=seed).next_state() < M


@pytest.mark.parametrize("seed", [0, -1, M, M + 1, 1.0, "1", None, True])
def test_invalid_seed_is_rejected_without_coercion(seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_params(A, C, M, seed)
    with pytest.raises((TypeError, ValueError)):
        LCG(seed=seed)


def test_single_step_uses_exact_integer_recurrence() -> None:
    """The first state is generated from seed 1, and arithmetic is integral."""
    assert lcg_step(1) == REFERENCE_STATES[0]
    previous = 123456789
    expected = (A * previous + C) % M
    result = lcg_step(previous)
    assert type(result) is int
    assert result == expected


def test_reference_vector_full_chain_and_uniform_range() -> None:
    """Check all 1000 transitions, rather than only spot checking endpoints."""
    rows = LCG(seed=1).generate_records(1000)
    assert len(rows) == 1000
    assert tuple(row["state"] for row in rows[:10]) == REFERENCE_STATES
    assert [row["state"] for row in rows[:3]] == list(REFERENCE_STATES[:3])
    assert rows[-1]["state"] == 522329230
    assert len({row["state"] for row in rows}) == 1000
    assert rows[0]["previous_state"] == 1

    previous = 1
    for index, row in enumerate(rows, start=1):
        assert row["index"] == index
        assert row["previous_state"] == previous
        assert (row["multiplier"], row["increment"], row["modulus"]) == (A, C, M)
        assert type(row["state"]) is int
        assert row["state"] == (A * previous + C) % M
        assert 1 <= row["state"] <= M - 1
        assert math.isfinite(row["uniform"])
        assert 0 < row["uniform"] < 1
        assert row["uniform"] == row["state"] / M
        previous = row["state"]


def test_restarted_generators_repeat_and_other_instances_are_isolated() -> None:
    first = LCG(seed=1)
    other_seed = LCG(seed=2)
    assert first.next_state() == REFERENCE_STATES[0]
    assert other_seed.next_state() == (2 * A) % M
    # Advancing another generator must not advance either seed-1 generator.
    other_seed.generate_records(7)
    assert first.next_state() == REFERENCE_STATES[1]
    restarted = LCG(seed=1)
    assert [row["state"] for row in restarted.generate_records(10)] == list(REFERENCE_STATES)
    assert [row["state"] for row in LCG(seed=1).generate_records(10)] == list(
        REFERENCE_STATES
    )
    first.reset()
    assert first.next_state() == REFERENCE_STATES[0]
    first.reset(seed=2)
    assert first.next_state() == (2 * A) % M


def test_next_uniform_consumes_exactly_one_new_state() -> None:
    generator = LCG(seed=1)
    assert generator.next_uniform() == REFERENCE_STATES[0] / M
    assert generator.next_state() == REFERENCE_STATES[1]


@pytest.mark.parametrize("count", [-1, 0, 1.5, "4", None, True])
def test_invalid_record_count_is_rejected(count: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        LCG().generate_records(count)


def test_skip_zero_small_and_large_offsets_match_direct_iteration() -> None:
    """Fast modular exponentiation agrees with an independent recurrence loop."""
    seed = 7
    assert skip_ahead(seed, 0) == seed
    state = seed
    checkpoints = {1, 2, 10, 1000, 4000, 120000}
    for offset in range(1, max(checkpoints) + 1):
        state = (A * state) % M
        if offset in checkpoints:
            assert skip_ahead(seed, offset) == state
            assert skip_ahead(seed, offset) == (seed * pow(A, offset, M)) % M


@pytest.mark.parametrize("offset", [-1, 1.2, "10", None, True])
def test_skip_rejects_invalid_offsets(offset: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        skip_ahead(1, offset)


def test_repeat_block_boundaries_do_not_overlap_or_consume_start_state() -> None:
    """A small design checks inclusive indices and contiguous consumption."""
    plan = repeat_block_plan(seed=1, orders=5, repetitions=3, uniforms_per_order=4)
    assert len(plan) == 3
    assert plan["repetition_id"].tolist() == [0, 1, 2]
    assert plan["draws_per_repetition"].tolist() == [20, 20, 20]
    assert plan["first_consumed_index"].tolist() == [1, 21, 41]
    assert plan["last_consumed_index"].tolist() == [20, 40, 60]
    assert plan.iloc[0]["start_state"] == 1

    for r, row in plan.iterrows():
        start = skip_ahead(1, 20 * r)
        assert row["start_state"] == start
        assert row["first_consumed_state"] == lcg_step(start)
        assert row["first_consumed_state"] != start
        assert row["end_state"] == skip_ahead(1, 20 * (r + 1))
        if r:
            previous = plan.iloc[r - 1]
            assert row["start_state"] == previous["end_state"]
            assert row["first_consumed_index"] == previous["last_consumed_index"] + 1


def test_full_repeat_plan_has_120000_consumed_indices() -> None:
    plan = repeat_block_plan()
    assert len(plan) == 30
    assert plan.iloc[0]["start_state"] == 1
    assert plan.iloc[0]["first_consumed_index"] == 1
    assert plan.iloc[-1]["last_consumed_index"] == 120000
    assert plan.iloc[-1]["end_state"] == skip_ahead(1, 120000)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("initial_seed", 0),
        ("multiplier", 16808),
        ("algorithm", "unknown"),
        ("ks_pvalue_method", "auto"),
    ],
)
def test_rng_configuration_rejects_unexpected_contract_changes(
    tmp_path: Path, field: str, replacement: object
) -> None:
    """Configuration edits must fail before any diagnostic sequence is generated."""
    source = Path(__file__).resolve().parents[1] / "config"
    destination = tmp_path / "config"
    destination.mkdir()
    for name in ("model.json", "distributions.json"):
        (destination / name).write_bytes((source / name).read_bytes())
    config = json.loads((source / "rng.json").read_text(encoding="utf-8"))
    config[field] = replacement
    (destination / "rng.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid RNG"):
        validate_rng_config(tmp_path)
