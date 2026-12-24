"""Compare F06 empirical inputs with the verified F04 training distributions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TRAINING_VARIABLES = (
    "interarrival_h",
    "pre_carrier_h",
    "transit_h",
    "promised_h",
)

GENERATED_SERIES = (
    ("sampled_gap_h", "interarrival_h", "all_sampled_arrivals"),
    ("eligible_sampled_gap_h", "interarrival_h", "orders_2_to_1000"),
    ("gap_h", "interarrival_h", "applied_including_30_initial_zeros"),
    ("pre_base_h", "pre_carrier_h", "base_orders"),
    ("transit_base_h", "transit_h", "base_orders"),
    ("promised_h", "promised_h", "base_orders"),
)


def training_values_from_empirical(empirical_df: pd.DataFrame, variable: str) -> np.ndarray:
    """Expand exact training atom frequencies; repeated observations retain their weight."""
    required = {"variable", "observed_value", "frequency"}
    if not required.issubset(empirical_df.columns):
        raise ValueError("F04 empirical CDF table is missing required columns.")
    if variable not in TRAINING_VARIABLES:
        raise ValueError(f"Unknown empirical input variable: {variable}.")
    rows = empirical_df.loc[empirical_df["variable"] == variable]
    if rows.empty:
        raise ValueError(f"F04 empirical CDF table has no {variable} rows.")
    observed = rows["observed_value"].to_numpy(dtype=float)
    frequency_float = rows["frequency"].to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(observed))
        or np.any(observed < 0)
        or not np.all(np.isfinite(frequency_float))
        or np.any(frequency_float < 1)
        or np.any(frequency_float != np.floor(frequency_float))
    ):
        raise ValueError(f"Invalid F04 empirical values or frequencies for {variable}.")
    return np.repeat(observed, frequency_float.astype(np.int64))


def _checked_values(values: pd.Series | np.ndarray, label: str) -> np.ndarray:
    """Reject missing, infinite, or negative generated durations."""
    data = np.asarray(values, dtype=float)
    if not data.size or not np.all(np.isfinite(data)) or np.any(data < 0):
        raise ValueError(f"Invalid duration values for {label}.")
    return data


def _describe(values: np.ndarray) -> dict[str, float | int]:
    """Use sample SD and linearly interpolated percentiles."""
    n = len(values)
    q50, q90, q95, q99 = np.percentile(values, [50, 90, 95, 99], method="linear")
    zero_count = int(np.count_nonzero(values == 0))
    return {
        "n": n,
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)) if n >= 2 else 0.0,
        "median": float(q50),
        "p90": float(q90),
        "p95": float(q95),
        "p99": float(q99),
        "zero_count": zero_count,
        "zero_rate": zero_count / n,
    }


def _ecdf_max_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Take the supremum of two right-continuous ECDFs on their union of atoms."""
    first_sorted = np.sort(first)
    second_sorted = np.sort(second)
    support = np.unique(np.concatenate((first_sorted, second_sorted)))
    first_cdf = np.searchsorted(first_sorted, support, side="right") / len(first_sorted)
    second_cdf = np.searchsorted(second_sorted, support, side="right") / len(second_sorted)
    return float(np.max(np.abs(first_cdf - second_cdf)))


def _generated_values(inputs_df: pd.DataFrame, column: str) -> np.ndarray:
    """Keep first-order sampled gaps separate from applied gaps."""
    if column == "eligible_sampled_gap_h":
        if "order_index" not in inputs_df:
            raise ValueError("simulation_inputs is missing order_index.")
        selected = inputs_df.loc[inputs_df["order_index"] > 1, "sampled_gap_h"]
    else:
        selected = inputs_df[column]
    return _checked_values(selected, column)


def diagnose_variates(
    empirical_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    inputs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Produce training versus generated marginals, correlations, and row checks.

    The empirical table is an F04 training-only derivative. F06 never opens the
    held-out validation observations for model development.
    """
    required_inputs = {
        "repeat_id", "order_index", "sampled_gap_h", "gap_h", "pre_base_h",
        "transit_base_h", "promised_h", "joint_row_index_1_based",
    }
    required_pool = {
        "joint_row_index_1_based", "pre_carrier_h", "transit_h", "promised_h"
    }
    if not required_inputs.issubset(inputs_df.columns):
        raise ValueError("simulation_inputs is missing F06 diagnostic columns.")
    if not required_pool.issubset(pool_df.columns) or pool_df.empty:
        raise ValueError("F04 joint service pool is missing diagnostic columns.")
    if inputs_df.empty:
        raise ValueError("simulation_inputs is empty.")

    training = {
        variable: training_values_from_empirical(empirical_df, variable)
        for variable in TRAINING_VARIABLES
    }
    rows = []
    zero_counts = {}
    for generated_name, training_name, scope in GENERATED_SERIES:
        actual = _checked_values(training[training_name], training_name)
        generated = _generated_values(inputs_df, generated_name)
        observed_summary = _describe(actual)
        generated_summary = _describe(generated)
        absolute_mean_difference = abs(generated_summary["mean"] - observed_summary["mean"])
        relative_mean_difference = (
            absolute_mean_difference / observed_summary["mean"]
            if observed_summary["mean"] != 0
            else None
        )
        row = {
            "generated_variable": generated_name,
            "training_variable": training_name,
            "scope": scope,
            **{f"training_{key}": value for key, value in observed_summary.items()},
            **{f"generated_{key}": value for key, value in generated_summary.items()},
            "absolute_mean_difference": absolute_mean_difference,
            "relative_mean_difference": relative_mean_difference,
            "ecdf_max_absolute_difference": _ecdf_max_distance(actual, generated),
        }
        rows.append(row)
        zero_counts[generated_name] = generated_summary["zero_count"]
    comparison = pd.DataFrame.from_records(rows)

    pairs = (
        ("pre_carrier_h", "transit_h", "pre_base_h", "transit_base_h"),
        ("pre_carrier_h", "promised_h", "pre_base_h", "promised_h"),
        ("transit_h", "promised_h", "transit_base_h", "promised_h"),
    )
    correlation_rows = []
    for train_x, train_y, gen_x, gen_y in pairs:
        training_rho = float(spearmanr(pool_df[train_x], pool_df[train_y]).statistic)
        generated_rho = float(spearmanr(inputs_df[gen_x], inputs_df[gen_y]).statistic)
        if not math.isfinite(training_rho) or not math.isfinite(generated_rho):
            raise ValueError(f"Undefined Spearman correlation for {train_x}/{train_y}.")
        correlation_rows.append(
            {
                "pair": f"{train_x}__{train_y}",
                "training_n": len(pool_df),
                "generated_n": len(inputs_df),
                "training_spearman": training_rho,
                "generated_spearman": generated_rho,
                "signed_difference": generated_rho - training_rho,
                "absolute_difference": abs(generated_rho - training_rho),
            }
        )
    correlations = pd.DataFrame.from_records(correlation_rows)

    indices = inputs_df["joint_row_index_1_based"].to_numpy(dtype=int)
    if np.any(indices < 1) or np.any(indices > len(pool_df)):
        raise ValueError("Generated joint row index is outside the F04 pool.")
    selected = pool_df.iloc[indices - 1][
        ["pre_carrier_h", "transit_h", "promised_h"]
    ].to_numpy(dtype=float)
    generated_triples = inputs_df[
        ["pre_base_h", "transit_base_h", "promised_h"]
    ].to_numpy(dtype=float)
    row_mismatch_count = int(np.count_nonzero(~np.all(selected == generated_triples, axis=1)))
    summary = {
        "training_source": "F04 empirical CDF and joint pool, training only",
        "comparison_policy": (
            "sampled_gap_h is the primary arrival marginal; "
            "initial applied zeros separate"
        ),
        "zero_counts": zero_counts,
        "joint_row_mismatch_count": row_mismatch_count,
        "transit_promised_training_spearman": float(correlations.iloc[2]["training_spearman"]),
        "transit_promised_generated_spearman": float(correlations.iloc[2]["generated_spearman"]),
        "limitations": [
            "Finite generated sample need not match training marginals exactly",
            "Shared-row empirical sampling preserves joint support, not exact sample correlations",
            "Independent empirical arrival gaps do not reproduce "
            "calendar or serial arrival patterns",
            "This training comparison is not held-out validation; F10 performs that check",
        ],
    }
    return comparison, correlations, summary
