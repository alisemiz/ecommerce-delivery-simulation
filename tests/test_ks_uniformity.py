"""Two sided one sample uniform KS tests using synthetic and LCG samples."""

import math
import statistics

import pytest
from scipy import stats

from delivery_sim.ks_uniformity import analyze_uniformity
from delivery_sim.rng import LCG


def test_synthetic_sample_checks_both_ecdf_sides_and_original_positions() -> None:
    """This three-value fixture is synthetic, not an empirical study sample."""
    values = [0.8, 0.1, 0.4]
    states = [80, 10, 40]
    table, result = analyze_uniformity(values, states)
    assert len(table) == 3
    assert table["rank"].tolist() == [1, 2, 3]
    assert table["original_index"].tolist() == [2, 3, 1]
    assert table["state"].tolist() == [10, 40, 80]
    assert table["uniform_sorted"].tolist() == pytest.approx([0.1, 0.4, 0.8])
    assert table["empirical_cdf_upper"].tolist() == pytest.approx([1 / 3, 2 / 3, 1])
    assert table["empirical_cdf_lower"].tolist() == pytest.approx([0, 1 / 3, 2 / 3])
    assert table["theoretical_cdf"].tolist() == pytest.approx([0.1, 0.4, 0.8])
    assert table["d_plus"].tolist() == pytest.approx([1 / 3 - 0.1, 2 / 3 - 0.4, 0.2])
    assert table["d_minus"].tolist() == pytest.approx([0.1, 0.4 - 1 / 3, 0.8 - 2 / 3])
    assert result["d_plus"] == pytest.approx(2 / 3 - 0.4)
    assert result["d_minus"] == pytest.approx(0.8 - 2 / 3)
    assert result["d"] == max(result["d_plus"], result["d_minus"])
    assert result["d_plus_rank"] == 2
    assert result["d_minus_rank"] == 3
    assert table.loc[table["is_max_d_plus"], "rank"].tolist() == [2]
    assert table.loc[table["is_max_d_minus"], "rank"].tolist() == [3]
    assert result["mean"] == pytest.approx(statistics.mean(values))
    assert result["sample_sd"] == pytest.approx(statistics.stdev(values))


def test_synthetic_sample_where_d_minus_is_larger() -> None:
    table, result = analyze_uniformity([0.9, 0.15, 0.6])
    assert result["d_plus"] == pytest.approx(1 / 3 - 0.15)
    assert result["d_minus"] == pytest.approx(0.6 - 1 / 3)
    assert result["d"] == result["d_minus"]
    assert result["d_plus_rank"] == 1
    assert result["d_minus_rank"] == 2
    assert table.loc[table["is_max_d_minus"], "rank"].tolist() == [2]


def test_manual_statistic_exact_scipy_p_and_critical_values_agree() -> None:
    values = [0.1, 0.4, 0.8]
    _, result = analyze_uniformity(values)
    independent = stats.kstest(values, "uniform", alternative="two-sided", method="exact")
    assert result["d"] == pytest.approx(independent.statistic, abs=1e-15)
    assert result["p_value_exact"] == pytest.approx(independent.pvalue, abs=1e-12)
    assert result["p_value_exact"] == pytest.approx(stats.kstwo.sf(result["d"], 3))
    assert result["critical_value_approx"] == pytest.approx(1.36 / math.sqrt(3))
    assert result["critical_value_exact"] == pytest.approx(stats.kstwo.ppf(0.95, 3))
    assert result["alpha"] == 0.05
    assert result["primary_decision"] == (
        "REJECTED" if independent.pvalue < 0.05 else "NOT_REJECTED"
    )


def test_nominal_decision_is_based_on_exact_p_value() -> None:
    rejected = analyze_uniformity([0.01, 0.02, 0.03, 0.04, 0.05])[1]
    not_rejected = analyze_uniformity([0.1, 0.3, 0.5, 0.7, 0.9])[1]
    assert rejected["p_value_exact"] < 0.05
    assert rejected["primary_decision"] == "REJECTED"
    assert not_rejected["p_value_exact"] >= 0.05
    assert not_rejected["primary_decision"] == "NOT_REJECTED"


@pytest.mark.parametrize("values", [[], [0], [1], [-0.1, 0.5], [0.5, 1.1], [math.nan], [math.inf]])
def test_empty_or_out_of_range_samples_are_rejected(values: list[float]) -> None:
    with pytest.raises((TypeError, ValueError)):
        analyze_uniformity(values)


def test_state_vector_must_match_sample_length() -> None:
    with pytest.raises((TypeError, ValueError)):
        analyze_uniformity([0.1, 0.2], [1])


def test_lcg_1000_reference_statistic_and_lossless_sorting() -> None:
    rows = LCG().generate_records(1000)
    values = [row["uniform"] for row in rows]
    states = [row["state"] for row in rows]
    table, result = analyze_uniformity(values, states)
    assert len(table) == 1000
    assert table["rank"].tolist() == list(range(1, 1001))
    assert sorted(table["original_index"].tolist()) == list(range(1, 1001))
    assert table["uniform_sorted"].is_monotonic_increasing
    assert sorted(table["state"].tolist()) == sorted(states)
    for row in table.itertuples(index=False):
        original = rows[row.original_index - 1]
        assert row.state == original["state"]
        assert row.uniform_sorted == original["uniform"]

    assert result["d_plus"] == pytest.approx(0.02896970616465888, abs=1e-12)
    assert result["d_minus"] == pytest.approx(0.02615806026996953, abs=1e-12)
    assert result["d"] == pytest.approx(0.02896970616465888, abs=1e-12)
    assert result["d_plus_rank"] == 801
    assert result["d_minus_rank"] == 340
    assert result["critical_value_approx"] == pytest.approx(0.04300697617828996, abs=1e-12)
    assert result["critical_value_exact"] == pytest.approx(0.042776500461245, abs=1e-7)
    assert result["p_value_exact"] == pytest.approx(0.3639524423076108, abs=1e-7)
    assert result["mean"] == pytest.approx(0.49796137935387036, abs=1e-12)
    assert result["sample_sd"] == pytest.approx(0.28076257813823624, abs=1e-12)
    assert result["primary_decision"] == "NOT_REJECTED"

    independent = stats.kstest(values, "uniform", alternative="two-sided", method="exact")
    assert result["d"] == pytest.approx(independent.statistic, abs=1e-12)
    assert result["p_value_exact"] == pytest.approx(independent.pvalue, abs=1e-10)


def test_repeated_analysis_is_deterministic() -> None:
    rows = LCG().generate_records(1000)
    values = [row["uniform"] for row in rows]
    states = [row["state"] for row in rows]
    first_table, first_result = analyze_uniformity(values, states)
    second_table, second_result = analyze_uniformity(values, states)
    assert first_table.equals(second_table)
    assert first_result == second_result
