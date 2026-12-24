"""Exact empirical and joint service models for the F04 input contract."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

JOINT_COLUMNS = ("pre_carrier_h", "transit_h", "promised_h")


def empirical_cdf(values) -> pd.DataFrame:
    """Return exact atom frequencies and right-continuous cumulative probabilities."""
    a = np.asarray(values, dtype=float)
    if len(a) == 0 or not np.all(np.isfinite(a)):
        raise ValueError("Ampirik örneklem boş veya sonlu değil.")
    observed, frequency = np.unique(a, return_counts=True)
    cumulative = np.cumsum(frequency)
    return pd.DataFrame(
        {
            "observed_value": observed,
            "frequency": frequency,
            "cumulative_frequency": cumulative,
            "cumulative_probability": cumulative / len(a),
        }
    )


def empirical_inverse(values, u: float) -> float:
    """Select x_(ceil(Nu)), with one-based rank and no interpolation."""
    if not (math.isfinite(u) and 0 < u < 1):
        raise ValueError("U açık (0,1) aralığında olmalıdır.")
    a = np.asarray(values, dtype=float)
    if len(a) == 0 or not np.all(np.isfinite(a)):
        raise ValueError("Ampirik örneklem boş veya sonlu değil.")
    return float(np.sort(a)[math.ceil(len(a) * u) - 1])


def joint_row(pool: pd.DataFrame, u: float) -> tuple[float, float, float]:
    """Select one complete historical triple by a shared uniform rank."""
    if not (math.isfinite(u) and 0 < u < 1):
        raise ValueError("U açık (0,1) aralığında olmalıdır.")
    if not all(column in pool for column in JOINT_COLUMNS) or pool.empty:
        raise ValueError("Ortak hizmet havuzu eksik.")
    row = pool.iloc[math.ceil(len(pool) * u) - 1]
    values = tuple(float(row[column]) for column in JOINT_COLUMNS)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Ortak hizmet satırı geçersiz.")
    return values
