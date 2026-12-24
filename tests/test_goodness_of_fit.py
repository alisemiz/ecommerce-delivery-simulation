"""F04 Pearson bins, atom accounting and nominal decision tests."""

import numpy as np
import pytest
from scipy import stats

from delivery_sim.goodness_of_fit import chi_square_test


def exponential_quantile_sample(n=150, scale=2.0):
    """Fixed quantile midpoints give an independent expected frequency reference."""
    probabilities = (np.arange(n) + 0.5) / n
    return stats.expon.ppf(probabilities, scale=scale)


def test_exponential_bins_cover_theoretical_tail_and_sum_to_n():
    values = exponential_quantile_sample()
    bins, result = chi_square_test(values, "exponential", {"scale": 2.0}, 0.0, 1)
    assert result["initial_bins"] == result["final_bins"] == 15
    assert result["free_parameters"] == 1
    assert bins.observed_count.sum() == len(values)
    assert bins.expected_count.sum() == pytest.approx(len(values), abs=1e-8)
    assert bins.expected_probability.sum() == pytest.approx(1, abs=1e-12)
    assert (bins.expected_count >= 5).all()
    assert bins.upper_bound.iloc[-1] == "+Infinity"
    assert result["degrees_of_freedom"] == 13
    assert result["decision"] == "NOT_REJECTED"


def test_normal_bins_cover_negative_and_positive_theoretical_tails():
    n = 150
    values = stats.norm.ppf((np.arange(n) + 0.5) / n, loc=0, scale=1)
    bins, result = chi_square_test(values, "normal", {"mu": 0.0, "sigma": 1.0}, 0.0, 2)
    assert bins.lower_bound.iloc[0] == "-Infinity"
    assert bins.upper_bound.iloc[-1] == "+Infinity"
    assert bins.observed_count.sum() == n
    assert bins.expected_count.sum() == pytest.approx(n)
    assert result["degrees_of_freedom"] == 12


def test_zero_atom_is_counted_once_and_mixture_df_includes_p0():
    values = np.r_[np.zeros(20), exponential_quantile_sample(180)]
    bins, result = chi_square_test(values, "exponential", {"scale": 2.0}, 0.1, 2)
    assert result["initial_bins"] == 16
    assert result["final_bins"] == 16
    assert bins.includes_zero_atom.sum() == 1
    atom = bins.loc[bins.includes_zero_atom].iloc[0]
    assert atom.observed_count == 20
    assert atom.expected_probability == pytest.approx(0.1)
    assert atom.expected_count == pytest.approx(20)
    assert bins.observed_count.sum() == 200
    assert bins.expected_count.sum() == pytest.approx(200)
    assert result["degrees_of_freedom"] == 16 - 1 - 2


def test_exact_internal_boundary_belongs_to_one_bin_only():
    values = exponential_quantile_sample().copy()
    values[0] = stats.expon.ppf(1 / 15, scale=2)
    bins, _ = chi_square_test(values, "exponential", {"scale": 2.0}, 0.0, 1)
    assert bins.observed_count.sum() == 150
    assert bins.observed_count.iloc[0] == 9
    assert bins.observed_count.iloc[1] == 11


def test_low_expected_atom_merges_with_adjacent_positive_bin():
    values = np.r_[0.0, exponential_quantile_sample(99)]
    bins, result = chi_square_test(values, "exponential", {"scale": 2.0}, 0.01, 2)
    assert result["initial_bins"] == 16
    assert result["final_bins"] == 15
    assert bins.includes_zero_atom.sum() == 1
    assert bins.includes_zero_atom.iloc[0]
    assert bins.expected_count.min() >= 5
    assert bins.observed_count.sum() == 100
    assert bins.expected_count.sum() == pytest.approx(100)
    assert bins.merged_from.iloc[0]


def test_manual_chi_square_scipy_p_and_critical_value_agree():
    values = exponential_quantile_sample().copy()
    values[:50] = 0.001
    bins, result = chi_square_test(values, "exponential", {"scale": 2.0}, 0.0, 1)
    manual = np.sum((bins.observed_count - bins.expected_count) ** 2 / bins.expected_count)
    cross = stats.chisquare(bins.observed_count, f_exp=bins.expected_count, ddof=1)
    assert result["chi_square"] == pytest.approx(manual)
    assert cross.statistic == pytest.approx(manual)
    assert result["p_value"] == pytest.approx(cross.pvalue)
    assert result["critical_value"] == pytest.approx(
        stats.chi2.ppf(0.95, result["degrees_of_freedom"])
    )
    assert result["decision"] == "REJECTED"


def test_nonpositive_degrees_of_freedom_is_not_applicable():
    _, result = chi_square_test(
        exponential_quantile_sample(), "exponential", {"scale": 2.0}, 0.0, 14
    )
    assert result["degrees_of_freedom"] == 0
    assert result["decision"] == "NOT_APPLICABLE"


def test_extreme_tail_underflow_does_not_claim_exact_probability_zero():
    values = np.full(150, 100.0)
    _, result = chi_square_test(values, "exponential", {"scale": 1.0}, 0.0, 1)
    assert result["decision"] == "REJECTED"
    assert 0 <= result["p_value"] < 0.05
