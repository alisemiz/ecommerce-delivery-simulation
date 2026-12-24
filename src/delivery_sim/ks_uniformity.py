"""Manual two-sided uniform KS steps and independent SciPy cross-checks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy
from scipy import stats


def _lag_correlation(values: np.ndarray, lag: int) -> float | None:
    """Pearson correlation of paired observations in production order."""
    if len(values) <= lag + 1:
        return None
    left, right = values[:-lag], values[lag:]
    if not np.ptp(left) or not np.ptp(right):
        return None
    return float(np.corrcoef(left, right)[0, 1])


def analyze_uniformity(
    uniforms: Sequence[float],
    states: Sequence[int] | None = None,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    """Calculate each KS step manually and compare with exact SciPy functions."""
    if not 0 < alpha < 1 or not math.isfinite(alpha):
        raise ValueError("alpha must be finite and inside (0, 1).")
    if len(uniforms) == 0:
        raise ValueError("Uniform sample cannot be empty.")
    values = []
    for value in uniforms:
        if isinstance(value, (bool, str, bytes)):
            raise ValueError("Uniform observations must be numeric values in (0, 1).")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Uniform observations must be numeric values in (0, 1).") from exc
        if not math.isfinite(numeric) or not 0 < numeric < 1:
            raise ValueError(f"Uniform observation outside (0, 1): {value!r}.")
        values.append(numeric)
    if states is not None and len(states) != len(values):
        raise ValueError("states and uniforms must have the same length.")
    data = np.asarray(values, dtype=float)
    ordered = sorted(
        ((value, original_index + 1, None if states is None else states[original_index])
         for original_index, value in enumerate(values)),
        key=lambda item: item[0],
    )
    n = len(ordered)
    rows = []
    for rank, (value, original_index, state) in enumerate(ordered, start=1):
        upper = rank / n
        lower = (rank - 1) / n
        rows.append(
            {
                "rank": rank,
                "original_index": original_index,
                "state": state,
                "uniform_sorted": value,
                "empirical_cdf_upper": upper,
                "empirical_cdf_lower": lower,
                "theoretical_cdf": value,
                "d_plus": upper - value,
                "d_minus": value - lower,
            }
        )
    frame = pd.DataFrame.from_records(rows)
    d_plus_index = int(frame["d_plus"].to_numpy().argmax())
    d_minus_index = int(frame["d_minus"].to_numpy().argmax())
    frame["is_max_d_plus"] = frame.index == d_plus_index
    frame["is_max_d_minus"] = frame.index == d_minus_index
    d_plus = float(frame.at[d_plus_index, "d_plus"])
    d_minus = float(frame.at[d_minus_index, "d_minus"])
    d = max(d_plus, d_minus)
    scipy_result = stats.kstest(data, "uniform", alternative="two-sided", method="exact")
    scipy_d = float(scipy_result.statistic)
    scipy_p = float(scipy_result.pvalue)
    direct_p = float(stats.kstwo.sf(d, n))
    finite_critical = float(stats.kstwo.ppf(1 - alpha, n))
    approximate_critical = 1.36 / math.sqrt(n)
    if not math.isclose(d, scipy_d, rel_tol=0, abs_tol=1e-12):
        raise ArithmeticError("Manual KS D and scipy.stats.kstest statistic disagree.")
    if not math.isclose(scipy_p, direct_p, rel_tol=0, abs_tol=1e-10):
        raise ArithmeticError("scipy.stats.kstest and scipy.stats.kstwo.sf disagree.")
    summary = {
        "sample_size": n,
        "alpha": alpha,
        "d_plus": d_plus,
        "d_minus": d_minus,
        "d": d,
        "d_plus_rank": d_plus_index + 1,
        "d_minus_rank": d_minus_index + 1,
        "d_plus_uniform": float(frame.at[d_plus_index, "uniform_sorted"]),
        "d_minus_uniform": float(frame.at[d_minus_index, "uniform_sorted"]),
        "critical_value_approx": approximate_critical,
        "critical_value_exact": finite_critical,
        "approximate_critical_value": approximate_critical,
        "finite_sample_critical_value": finite_critical,
        "p_value_exact": scipy_p,
        "scipy_statistic": scipy_d,
        "scipy_p_value": scipy_p,
        "scipy_kstwo_sf": direct_p,
        "scipy_method": "kstest(method='exact', alternative='two-sided')",
        "scipy_version": scipy.__version__,
        "primary_decision": "REJECTED" if scipy_p < alpha else "NOT_REJECTED",
        "approximate_decision": "REJECTED" if d > approximate_critical else "NOT_REJECTED",
        "finite_critical_decision": "REJECTED" if d > finite_critical else "NOT_REJECTED",
        "count": n,
        "minimum": float(np.min(data)),
        "maximum": float(np.max(data)),
        "mean": float(np.mean(data)),
        "median": float(np.median(data)),
        "sample_sd": float(np.std(data, ddof=1)) if n > 1 else None,
        "sample_variance": float(np.var(data, ddof=1)) if n > 1 else None,
        "q1": float(np.quantile(data, 0.25)),
        "q3": float(np.quantile(data, 0.75)),
        "repeated_state_count": None if states is None else n - len(set(states)),
        "out_of_range_count": 0,
        "lag_1_correlation": _lag_correlation(data, 1),
        "lag_2_correlation": _lag_correlation(data, 2),
        "lag_5_correlation": _lag_correlation(data, 5),
        "uniform_theoretical_mean": 0.5,
        "uniform_theoretical_variance": 1 / 12,
        "uniform_theoretical_sd": math.sqrt(1 / 12),
    }
    return frame, summary
