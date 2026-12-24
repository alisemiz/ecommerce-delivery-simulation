"""Predeclared Pearson chi-square bins and nominal goodness-of-fit decisions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
CONDITIONAL_BINS = 15


def scipy_distribution(family: str, parameters: dict):
    """Build a frozen SciPy distribution using the F04 parameter convention."""
    if family == "exponential":
        return stats.expon(loc=0, scale=parameters["scale"])
    if family == "gamma":
        return stats.gamma(parameters["shape"], loc=0, scale=parameters["scale"])
    if family == "lognormal":
        return stats.lognorm(parameters["sigma"], loc=0, scale=math.exp(parameters["mu"]))
    if family == "weibull":
        return stats.weibull_min(parameters["shape"], loc=0, scale=parameters["scale"])
    if family == "normal":
        return stats.norm(loc=parameters["mu"], scale=parameters["sigma"])
    raise ValueError(f"Bilinmeyen dağılım: {family}")


def _bound(value: float) -> str | float:
    if np.isneginf(value):
        return "-Infinity"
    if np.isposinf(value):
        return "+Infinity"
    return float(value)


def chi_square_test(
    values, family: str, parameters: dict, p0: float, free_parameter_count: int
) -> tuple[pd.DataFrame, dict]:
    """Test full-sample mixed/continuous null using 15 conditional probability bins."""
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.all(np.isfinite(a)) or not 0 <= p0 < 1:
        raise ValueError("Ki-kare için geçersiz örneklem veya sıfır kütlesi.")
    if family == "normal" and p0:
        raise ValueError("Normal karşılaştırması karma sıfır atomu taşımaz.")
    if family != "normal" and np.any(a < 0):
        raise ValueError("Negatif süre pozitif dağılımla sınanamaz.")
    n = len(a)
    distribution = scipy_distribution(family, parameters)
    support_left = -math.inf if family == "normal" else 0.0
    probs = np.linspace(0, 1, CONDITIONAL_BINS + 1)[1:-1]
    interior = np.asarray(distribution.ppf(probs), dtype=float)
    if not np.all(np.isfinite(interior)) or np.any(np.diff(interior) <= 0):
        raise ValueError("Tekrarlanan/geçersiz teorik sınıf sınırı; test uygulanamaz.")
    boundaries = np.r_[support_left, interior, math.inf]
    rows = []
    if p0:
        rows.append(
            {
                "lower_bound": 0.0,
                "upper_bound": 0.0,
                "includes_zero_atom": True,
                "observed_count": int(np.count_nonzero(a == 0)),
                "expected_probability": p0,
                "merged_from": "atom",
            }
        )
    positive = a[a > 0] if p0 else a
    counts, _ = np.histogram(positive, bins=boundaries)
    for index, observed in enumerate(counts):
        lower, upper = boundaries[index : index + 2]
        if index == 0:
            lower_cdf = 0.0
        else:
            lower_cdf = float(distribution.cdf(lower))
        probability = (
            float(distribution.sf(lower))
            if np.isposinf(upper)
            else float(distribution.cdf(upper)) - lower_cdf
        )
        if probability <= 0 or not math.isfinite(probability):
            raise ValueError("Teorik sınıf olasılığı geçersiz.")
        rows.append(
            {
                "lower_bound": _bound(lower),
                "upper_bound": _bound(upper),
                "includes_zero_atom": False,
                "observed_count": int(observed),
                "expected_probability": probability * (1 - p0),
                "merged_from": str(index + 1),
            }
        )
    initial_bins = len(rows)
    if sum(row["observed_count"] for row in rows) != n:
        raise ValueError("Gözlemler teorik destek dışında kaldı.")
    probability_total = sum(row["expected_probability"] for row in rows)
    if not math.isclose(probability_total, 1, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Teorik olasılık toplamı 1 değil.")

    merges = []
    while len(rows) > 1:
        low = next(
            (i for i, row in enumerate(rows) if n * row["expected_probability"] < 5 - 1e-9), None
        )
        if low is None:
            break
        neighbor = low - 1 if low else 1
        left, right = sorted((low, neighbor))
        first, second = rows[left], rows[right]
        merged = {
            "lower_bound": first["lower_bound"],
            "upper_bound": second["upper_bound"],
            "includes_zero_atom": first["includes_zero_atom"] or second["includes_zero_atom"],
            "observed_count": first["observed_count"] + second["observed_count"],
            "expected_probability": first["expected_probability"] + second["expected_probability"],
            "merged_from": first["merged_from"] + "+" + second["merged_from"],
        }
        merges.append(
            {
                "left": first["merged_from"],
                "right": second["merged_from"],
                "result": merged["merged_from"],
            }
        )
        rows[left : right + 1] = [merged]
    for index, row in enumerate(rows, 1):
        row["bin_id"] = index
        row["boundary_rule"] = (
            "atom"
            if row["lower_bound"] == row["upper_bound"]
            else ("[lower,upper]" if index == len(rows) else "[lower,upper)")
        )
        row["expected_count"] = n * row["expected_probability"]
        row["chi_square_contribution"] = (row["observed_count"] - row["expected_count"]) ** 2 / row[
            "expected_count"
        ]
    table = pd.DataFrame(rows)
    if (
        sum(table.observed_count) != n
        or not math.isclose(sum(table.expected_count), n, abs_tol=1e-7)
        or any(table.expected_count < 5 - 1e-8)
    ):
        raise ValueError("Birleştirme sonrası frekans değişmezi bozuldu.")
    degrees = len(rows) - 1 - free_parameter_count
    statistic = float(sum(table.chi_square_contribution))
    summary = {
        "n": n,
        "initial_bins": initial_bins,
        "final_bins": len(rows),
        "free_parameters": free_parameter_count,
        "degrees_of_freedom": degrees,
        "chi_square": statistic,
        "critical_value": None,
        "p_value": None,
        "alpha": ALPHA,
        "decision": "NOT_APPLICABLE",
        "merges": merges,
        "assumptions": "i.i.d. nominal Pearson; parameters estimated from individual observations",
        "limitations": "data-dependent bins and serial/temporal dependence; asymptotic p",
    }
    if degrees > 0:
        summary["critical_value"] = float(stats.chi2.ppf(1 - ALPHA, degrees))
        summary["p_value"] = float(stats.chi2.sf(statistic, degrees))
        summary["decision"] = "REJECTED" if summary["p_value"] < ALPHA else "NOT_REJECTED"
    return table, summary
