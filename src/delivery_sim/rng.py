"""Exact Park–Miller states and fixed-length future replication block planning."""

from __future__ import annotations

import pandas as pd

A = 16807
C = 0
M = 2147483647


def validate_params(a: int, c: int, m: int, seed: int) -> None:
    """Reject invalid types, states, and deviations from the F05 contract."""
    for name, value in (("a", a), ("c", c), ("m", m), ("seed", seed)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer, not {type(value).__name__}.")
    if (a, c, m) != (A, C, M):
        raise ValueError(f"Unexpected LCG parameters {(a, c, m)}; expected {(A, C, M)}.")
    if not 1 <= seed < m:
        raise ValueError(f"seed must be in [1, {m - 1}], got {seed}.")


def lcg_step(state: int, a: int = A, c: int = C, m: int = M) -> int:
    """Apply one exact integer LCG transition; the initial state is not a draw."""
    validate_params(a, c, m, state)
    next_state = (a * state + c) % m
    if not 1 <= next_state < m:
        raise ArithmeticError("LCG transition left the valid nonzero state range.")
    return next_state


class LCG:
    """Independent, resettable generator with no module-global mutable state."""

    def __init__(self, seed: int = 1, a: int = A, c: int = C, m: int = M) -> None:
        validate_params(a, c, m, seed)
        self.seed = seed
        self.state = seed
        self.a = a
        self.c = c
        self.m = m
        self.index = 0

    def reset(self, seed: int | None = None) -> None:
        """Restart from the original or another explicitly valid seed."""
        value = self.seed if seed is None else seed
        validate_params(self.a, self.c, self.m, value)
        self.seed = value
        self.state = value
        self.index = 0

    def next_state(self) -> int:
        """Advance and return one integer state."""
        self.state = lcg_step(self.state, self.a, self.c, self.m)
        self.index += 1
        return self.state

    def next_uniform(self) -> float:
        """Advance once and map the new state to the open unit interval."""
        return self.next_state() / self.m

    def generate_records(self, n: int) -> list[dict[str, int | float]]:
        """Record the exact transition chain and unrounded double mapping."""
        if type(n) is not int or n <= 0:
            raise ValueError("n must be a positive integer.")
        records = []
        for _ in range(n):
            previous_state = self.state
            state = self.next_state()
            uniform = state / self.m
            if not 0 < uniform < 1:
                raise ArithmeticError("LCG uniform value is outside (0, 1).")
            records.append(
                {
                    "index": self.index,
                    "previous_state": previous_state,
                    "multiplier": self.a,
                    "increment": self.c,
                    "modulus": self.m,
                    "state": state,
                    "uniform": uniform,
                }
            )
        return records


def skip_ahead(seed: int, offset: int, a: int = A, m: int = M) -> int:
    """Return the state after offset steps using modular exponentiation."""
    validate_params(a, C, m, seed)
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer.")
    return (seed * pow(a, offset, m)) % m


def repeat_block_plan(
    seed: int = 1,
    orders: int = 1000,
    repetitions: int = 30,
    uniforms_per_order: int = 4,
) -> pd.DataFrame:
    """Plan block boundaries without generating any experimental uniform stream."""
    validate_params(A, C, M, seed)
    for name, value in (
        ("orders", orders),
        ("repetitions", repetitions),
        ("uniforms_per_order", uniforms_per_order),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    draws = orders * uniforms_per_order
    records = []
    for r in range(repetitions):
        first_index = r * draws + 1
        last_index = (r + 1) * draws
        start_state = skip_ahead(seed, first_index - 1)
        records.append(
            {
                "repetition_id": r,
                "start_state": start_state,
                "first_consumed_index": first_index,
                "last_consumed_index": last_index,
                "first_consumed_state": lcg_step(start_state),
                "end_state": skip_ahead(seed, last_index),
                "draws_per_repetition": draws,
            }
        )
    return pd.DataFrame.from_records(records)
