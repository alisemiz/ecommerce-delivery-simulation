"""F04 MLE, mixture likelihood and parameter convention checks."""

import math

import numpy as np
import pytest
from scipy import stats

from delivery_sim.distribution_fitting import (
    choose_models,
    fit_candidate,
    mixed_cdf,
    mixed_ppf,
    model_moments,
)


def test_exponential_mle_matches_independent_mean_formula():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = fit_candidate(values, "exponential")
    theta = float(np.mean(values))
    expected_ll = -len(values) * math.log(theta) - sum(values) / theta
    assert result["parameters"]["scale"] == pytest.approx(theta)
    assert result["parameters"]["rate"] == pytest.approx(1 / theta)
    assert result["fixed_parameters"] == {"loc": 0}
    assert result["free_parameter_count"] == 1
    assert result["log_likelihood"] == pytest.approx(expected_ll)
    assert result["aic"] == pytest.approx(2 - 2 * expected_ll)
    assert result["bic"] == pytest.approx(math.log(5) - 2 * expected_ll)
    assert result["comparison_group"] == "full_continuous"


def test_gamma_shape_scale_rate_and_fixed_location():
    values = np.array([0.4, 0.9, 1.2, 2.1, 3.5, 4.2, 5.1])
    result = fit_candidate(values, "gamma")
    params = result["parameters"]
    assert params["shape"] > 0 and params["scale"] > 0
    assert params["rate"] == pytest.approx(1 / params["scale"])
    assert params["shape"] * params["scale"] == pytest.approx(np.mean(values), rel=1e-5)
    assert result["free_parameter_count"] == 2
    assert result["fixed_parameters"] == {"loc": 0}
    expected_ll = np.sum(stats.gamma.logpdf(values, params["shape"], loc=0, scale=params["scale"]))
    assert result["log_likelihood"] == pytest.approx(expected_ll)


def test_lognormal_mu_sigma_are_log_space_mle():
    values = np.exp(np.array([-1.0, -0.5, 0.0, 0.4, 0.9, 1.5]))
    result = fit_candidate(values, "lognormal")
    params = result["parameters"]
    log_values = np.log(values)
    assert params["mu"] == pytest.approx(np.mean(log_values))
    assert params["sigma"] == pytest.approx(np.std(log_values, ddof=0))
    assert params["scale"] == pytest.approx(math.exp(params["mu"]))
    assert result["free_parameter_count"] == 2
    assert result["fixed_parameters"] == {"loc": 0}


def test_weibull_shape_and_scale_match_scipy_likelihood_convention():
    values = np.array([0.3, 0.8, 1.4, 2.2, 3.0, 4.5, 7.1])
    result = fit_candidate(values, "weibull")
    params = result["parameters"]
    assert params["shape"] > 0 and params["scale"] > 0
    assert result["free_parameter_count"] == 2
    assert result["fixed_parameters"] == {"loc": 0}
    expected_ll = sum(
        stats.weibull_min.logpdf(values, params["shape"], loc=0, scale=params["scale"])
    )
    assert result["log_likelihood"] == pytest.approx(expected_ll)


def test_normal_full_sample_reports_negative_risk_and_separate_likelihood_group():
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    result = fit_candidate(values, "normal")
    params = result["parameters"]
    assert params["mu"] == pytest.approx(2.0)
    assert params["sigma"] == pytest.approx(np.std(values, ddof=0))
    assert result["negative_probability"] == pytest.approx(stats.norm.cdf(0, 2, params["sigma"]))
    assert result["negative_probability"] > 0
    assert result["comparison_group"] == "full_continuous_normal_comparison"
    assert result["fixed_parameters"] == {}
    assert result["free_parameter_count"] == 2


def test_zero_mass_mixed_likelihood_and_information_criteria():
    values = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    result = fit_candidate(values, "exponential")
    p0 = 2 / 6
    scale = 2.5
    positive_ll = -4 * math.log(scale) - 10 / scale
    full_ll = 2 * math.log(p0) + 4 * math.log1p(-p0) + positive_ll
    assert result["p0"] == pytest.approx(p0)
    assert result["zero_count"] == 2
    assert result["parameters"]["scale"] == pytest.approx(scale)
    assert result["free_parameter_count"] == 2  # rate/scale plus estimated p0
    assert result["positive_log_likelihood"] == pytest.approx(positive_ll)
    assert result["log_likelihood"] == pytest.approx(full_ll)
    assert result["aic"] == pytest.approx(4 - 2 * full_ll)
    assert result["bic"] == pytest.approx(2 * math.log(6) - 2 * full_ll)
    assert result["comparison_group"] == "full_mixed"


def test_mixed_cdf_zero_jump_and_full_moments():
    parameters = {"scale": 2.0, "rate": 0.5}
    cdf = mixed_cdf(np.array([-1.0, 0.0, 1.0, 100.0]), "exponential", parameters, 0.25)
    assert cdf[0] == 0
    assert cdf[1] == 0.25
    assert cdf[2] == pytest.approx(0.25 + 0.75 * (1 - math.exp(-0.5)))
    assert cdf[3] > 0.999
    mean, sd = model_moments("exponential", parameters, 0.25)
    assert mean == pytest.approx(1.5)
    assert sd == pytest.approx(math.sqrt(3.75))


def test_mixed_inverse_atom_threshold_and_continuous_quantile():
    parameters = {"scale": 2.0, "rate": 0.5}
    values = mixed_ppf([0.1, 0.25, 0.625], "exponential", parameters, 0.25)
    assert values[0] == values[1] == 0
    assert values[2] == pytest.approx(2 * math.log(2))
    with pytest.raises(ValueError):
        mixed_ppf([0], "exponential", parameters, 0.25)
    with pytest.raises(ValueError):
        mixed_ppf([1], "exponential", parameters, 0.25)


@pytest.mark.parametrize(
    "values", [[1.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [1.0, -1.0, 3.0], [1.0, np.inf, 3.0]]
)
def test_invalid_or_constant_samples_are_rejected(values):
    with pytest.raises(ValueError):
        fit_candidate(values, "exponential")


def test_all_rejected_uses_empirical_and_joint_fallback():
    fits = [
        {
            "variable": variable,
            "candidate": candidate,
            "fit_status": "SUCCESS",
            "test_status": "REJECTED",
            "aic": float(index),
            "selection_status": "NOT_SELECTED",
        }
        for variable in ("interarrival_h", "pre_carrier_h", "transit_h", "promised_h")
        for index, candidate in enumerate(("exponential", "gamma", "lognormal", "weibull"))
    ]
    selection = choose_models(fits)
    assert selection[0]["selected_model"] == "empirical"
    assert [row["selected_model"] for row in selection[1:]] == ["joint_empirical"] * 3
    fits[2]["test_status"] = "NOT_REJECTED"
    assert choose_models(fits)[0]["selected_model"] == "lognormal"
