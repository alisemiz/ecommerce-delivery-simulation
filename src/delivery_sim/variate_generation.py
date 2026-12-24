"""F06 stepwise inverse empirical CDF and joint historical-row selection."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np
import pandas as pd

CDF_COLUMNS = (
    "observed_value",
    "frequency",
    "cumulative_frequency",
    "cumulative_probability",
    "variable",
)
JOINT_POOL_COLUMNS = (
    "joint_row_index_1_based",
    "pre_carrier_h",
    "transit_h",
    "promised_h",
)


def _integer(name: str, value: object, minimum: int) -> int:
    """Accept integral scalar types, but never coerce floats or booleans."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}.") from exc
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(result)


def _uniform(u: object) -> float:
    """Accept a finite, numeric IEEE 754 uniform strictly inside (0, 1)."""
    if isinstance(u, (bool, str, bytes)):
        raise ValueError("uniform must be numeric and strictly inside (0, 1).")
    try:
        value = float(u)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("uniform must be numeric and strictly inside (0, 1).") from exc
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("uniform must be finite and strictly inside (0, 1).")
    return value


def rank_from_uniform(n: int, u: float) -> int:
    """Select the one-based rank ceil(n*u) for a supplied double uniform.

    Multiplication in this display-friendly path is floating point. For LCG
    inputs, rank_from_state uses integer arithmetic and is authoritative.
    """
    sample_size = _integer("n", n, 1)
    uniform = _uniform(u)
    rank = math.ceil(sample_size * uniform)
    if not 1 <= rank <= sample_size:
        raise ArithmeticError("uniform rank fell outside the empirical sample.")
    return rank


def rank_from_state(n: int, state: int, modulus: int) -> int:
    """Compute ceil(n*state/modulus) exactly with integer arithmetic."""
    sample_size = _integer("n", n, 1)
    mod = _integer("modulus", modulus, 2)
    positive_state = _integer("state", state, 1)
    if positive_state >= mod:
        raise ValueError("state must be smaller than modulus.")
    return (sample_size * positive_state + mod - 1) // mod


@dataclass(frozen=True)
class EmpiricalDistribution:
    """Validated compressed CDF with original observation frequencies retained."""

    variable: str
    values: np.ndarray
    frequencies: np.ndarray
    cumulative_frequencies: np.ndarray
    n: int

    @classmethod
    def from_cdf_table(cls, frame: pd.DataFrame, variable: str) -> EmpiricalDistribution:
        """Validate one F04 atom series and preserve its cumulative ranks."""
        if not isinstance(frame, pd.DataFrame) or not set(CDF_COLUMNS).issubset(frame.columns):
            raise ValueError("Empirical CDF table is missing required columns.")
        if not isinstance(variable, str) or not variable:
            raise ValueError("Empirical variable name must be nonempty text.")
        selected = frame.loc[frame["variable"] == variable]
        if selected.empty:
            raise ValueError(f"Empirical CDF has no rows for {variable!r}.")
        try:
            values = pd.to_numeric(selected["observed_value"], errors="raise").to_numpy(
                dtype=float
            )
            frequencies_float = pd.to_numeric(
                selected["frequency"], errors="raise"
            ).to_numpy(dtype=float)
            cumulative_float = pd.to_numeric(
                selected["cumulative_frequency"], errors="raise"
            ).to_numpy(dtype=float)
            probabilities = pd.to_numeric(
                selected["cumulative_probability"], errors="raise"
            ).to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Empirical CDF has nonnumeric fields for {variable!r}.") from exc
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"Empirical values for {variable!r} must be finite and nonnegative.")
        if np.any(np.diff(values) <= 0):
            raise ValueError(f"Empirical values for {variable!r} must be strictly increasing.")
        if (
            not np.all(np.isfinite(frequencies_float))
            or np.any(frequencies_float <= 0)
            or np.any(frequencies_float != np.floor(frequencies_float))
        ):
            raise ValueError(f"Empirical frequencies for {variable!r} must be positive integers.")
        frequencies = frequencies_float.astype(np.int64)
        expected_cumulative = np.cumsum(frequencies)
        if (
            not np.all(np.isfinite(cumulative_float))
            or np.any(cumulative_float != np.floor(cumulative_float))
            or not np.array_equal(cumulative_float, expected_cumulative)
        ):
            raise ValueError(f"Empirical cumulative frequencies for {variable!r} disagree.")
        n = int(expected_cumulative[-1])
        if (
            not np.all(np.isfinite(probabilities))
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities, expected_cumulative / n, atol=1e-12, rtol=0)
            or probabilities[-1] != 1
        ):
            raise ValueError(f"Empirical cumulative probabilities for {variable!r} disagree.")
        return cls(variable, values, frequencies, expected_cumulative, n)

    def select_rank(self, rank: int) -> float:
        """Find the first compressed atom with cumulative frequency >= rank."""
        integer_rank = _integer("rank", rank, 1)
        if integer_rank > self.n:
            raise ValueError(f"rank must be <= {self.n}.")
        index = int(np.searchsorted(self.cumulative_frequencies, integer_rank, side="left"))
        return float(self.values[index])

    def select_uniform(self, u: float) -> tuple[int, float]:
        """Return rank and observation for a fixed or diagnostic uniform."""
        rank = rank_from_uniform(self.n, u)
        return rank, self.select_rank(rank)

    def select_state(self, state: int, modulus: int) -> tuple[int, float]:
        """Return exact LCG rank and corresponding empirical observation."""
        rank = rank_from_state(self.n, state, modulus)
        return rank, self.select_rank(rank)


def validate_joint_pool(pool: pd.DataFrame) -> pd.DataFrame:
    """Verify the F04 row index and all three nonnegative finite durations."""
    if not isinstance(pool, pd.DataFrame) or list(pool.columns) != list(JOINT_POOL_COLUMNS):
        raise ValueError("Joint pool must have the four expected columns in order.")
    if pool.empty:
        raise ValueError("Joint pool cannot be empty.")
    try:
        indices = pd.to_numeric(pool["joint_row_index_1_based"], errors="raise").to_numpy()
        durations = pool[list(JOINT_POOL_COLUMNS[1:])].apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Joint pool contains nonnumeric index or duration values.") from exc
    if not np.array_equal(indices, np.arange(1, len(pool) + 1)):
        raise ValueError("Joint pool indices must be contiguous, ordered, and one based.")
    if not np.all(np.isfinite(durations)) or np.any(durations < 0):
        raise ValueError("Joint pool durations must be finite and nonnegative.")
    return pool


def select_joint_row(pool: pd.DataFrame, rank: int) -> tuple[float, float, float]:
    """Select one complete triple from a previously validated joint pool."""
    integer_rank = _integer("joint rank", rank, 1)
    if not isinstance(pool, pd.DataFrame) or integer_rank > len(pool):
        raise ValueError("Joint rank exceeds the pool size.")
    if not set(JOINT_POOL_COLUMNS).issubset(pool.columns):
        raise ValueError("Joint pool is missing required columns.")
    row = pool.iloc[integer_rank - 1]
    if row["joint_row_index_1_based"] != integer_rank:
        raise ValueError("Joint pool row index does not match its rank.")
    triple = tuple(float(row[column]) for column in JOINT_POOL_COLUMNS[1:])
    if not all(math.isfinite(value) and value >= 0 for value in triple):
        raise ValueError("Selected joint durations must be finite and nonnegative.")
    return triple
