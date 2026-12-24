"""F04 training-only distribution fits, selection and reproducible artifacts."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from delivery_sim.empirical_models import JOINT_COLUMNS, empirical_cdf
from delivery_sim.goodness_of_fit import chi_square_test, scipy_distribution
from delivery_sim.statistical_analysis import (
    EXPECTED_SHA,
    acf,
    calendar_counts,
    correlations,
    read_training,
    sha256,
    write_csv,
    write_json,
)

VARIABLES = ("interarrival_h", "pre_carrier_h", "transit_h", "promised_h")
FAMILIES = ("exponential", "gamma", "lognormal", "weibull", "normal")
SPEC_SHA = "685c4eb5137aa878d6ea2c9fe4786e3acdf9e28c20ce02af18ae7f11dcc6c4de"
RAW_SHA = "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf"
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_B = 199


def fit_candidate(values, family: str) -> dict:
    """Fit one candidate by individual-observation MLE with fixed zero location."""
    a = np.asarray(values, dtype=float)
    if len(a) < 3 or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Yetersiz, negatif veya sonlu olmayan örneklem.")
    n, n0 = len(a), int(np.count_nonzero(a == 0))
    positive = a[a > 0]
    if len(positive) < 3 or np.ptp(positive) == 0:
        raise ValueError("Pozitif örneklem yetersiz veya sabit; deterministik aday gerekir.")
    p0 = n0 / n if family != "normal" else 0.0
    sample = a if family == "normal" else positive
    captured = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if family == "exponential":
            scale = float(stats.expon.fit(sample, floc=0)[1])
            parameters = {"scale": scale, "rate": 1 / scale}
            q = 1
        elif family == "gamma":
            shape, _, scale = stats.gamma.fit(sample, floc=0)
            parameters = {"shape": float(shape), "scale": float(scale), "rate": 1 / float(scale)}
            q = 2
        elif family == "lognormal":
            sigma, _, scale = stats.lognorm.fit(sample, floc=0)
            parameters = {"mu": float(np.log(scale)), "sigma": float(sigma), "scale": float(scale)}
            q = 2
        elif family == "weibull":
            shape, _, scale = stats.weibull_min.fit(sample, floc=0)
            parameters = {"shape": float(shape), "scale": float(scale)}
            q = 2
        elif family == "normal":
            mu, sigma = stats.norm.fit(sample)
            parameters = {"mu": float(mu), "sigma": float(sigma)}
            q = 2
        else:
            raise ValueError(f"Bilinmeyen aday: {family}")
        captured = [str(w.message) for w in caught]
    if not all(math.isfinite(v) for v in parameters.values()):
        raise ValueError("Tahmin edilen parametre sonlu değil.")
    if any(v <= 0 for k, v in parameters.items() if k in {"shape", "scale", "sigma", "rate"}):
        raise ValueError("Ölçek/şekil pozitif olmalı.")
    distribution = scipy_distribution(family, parameters)
    density = np.asarray(distribution.logpdf(sample), dtype=float)
    if not np.all(np.isfinite(density)):
        raise ValueError("Log yoğunluk sonlu değil.")
    positive_log_likelihood = float(np.sum(density))
    if family == "normal":
        log_likelihood = positive_log_likelihood
        group = "full_continuous_normal_comparison" if n0 else "full_continuous"
        negative_probability = float(distribution.cdf(0))
    else:
        log_likelihood = positive_log_likelihood
        if n0:
            log_likelihood += n0 * math.log(p0) + len(positive) * math.log1p(-p0)
            q += 1
        group = "full_mixed" if n0 else "full_continuous"
        negative_probability = 0.0
    if not math.isfinite(log_likelihood):
        raise ValueError("Log-olabilirlik sonlu değil.")
    return {
        "candidate": family,
        "fitting_sample": "full_mixed"
        if n0 and family != "normal"
        else "full_normal_comparison"
        if family == "normal"
        else "full_positive",
        "n": n,
        "n_positive": len(positive),
        "zero_count": n0,
        "p0": p0,
        "parameter_names": list(parameters),
        "parameters": parameters,
        "fixed_parameters": {"loc": 0} if family != "normal" else {},
        "free_parameter_count": q,
        "positive_log_likelihood": positive_log_likelihood,
        "log_likelihood": log_likelihood,
        "aic": 2 * q - 2 * log_likelihood,
        "bic": q * math.log(n) - 2 * log_likelihood,
        "negative_probability": negative_probability,
        "fit_status": "SUCCESS",
        "warnings": captured,
        "comparison_group": group,
        "support": "real" if family == "normal" else "nonnegative_with_atom" if n0 else "positive",
        "inverse_cdf_method": "SciPy ppf; zero atom threshold first"
        if n0 and family != "normal"
        else "SciPy ppf",
    }


def mixed_cdf(x, family: str, parameters: dict, p0: float):
    """Full CDF, including an exact atom at zero when present."""
    a = np.asarray(x, dtype=float)
    distribution = scipy_distribution(family, parameters)
    if family == "normal":
        return distribution.cdf(a)
    return np.where(a < 0, 0.0, np.where(a == 0, p0, p0 + (1 - p0) * distribution.cdf(a)))


def mixed_ppf(p, family: str, parameters: dict, p0: float):
    """Full inverse CDF with an exact zero atom; no endpoint infinities expected."""
    probabilities = np.asarray(p, dtype=float)
    if np.any((probabilities <= 0) | (probabilities >= 1)):
        raise ValueError("Yüzdelik olasılığı açık (0,1) aralığında olmalıdır.")
    distribution = scipy_distribution(family, parameters)
    if family == "normal":
        return distribution.ppf(probabilities)
    conditional = np.clip(
        (probabilities - p0) / (1 - p0), np.finfo(float).tiny, np.nextafter(1.0, 0.0)
    )
    return np.where(probabilities <= p0, 0.0, distribution.ppf(conditional))


def model_moments(family: str, parameters: dict, p0: float) -> tuple[float, float]:
    """Return full mixed-model mean and standard deviation."""
    distribution = scipy_distribution(family, parameters)
    mean, variance = distribution.stats(moments="mv")
    mean, variance = float(mean), float(variance)
    full_mean = (1 - p0) * mean
    second = (1 - p0) * (variance + mean * mean)
    return full_mean, math.sqrt(max(0.0, second - full_mean * full_mean))


def _check_prior_evidence(root: Path, frame: pd.DataFrame) -> dict:
    """Recompute F03 reference numbers without validation observations."""
    if sha256(root / "docs/TECHNICAL_SPEC.md") != SPEC_SHA:
        raise ValueError("Teknik şartname hash'i değişti.")
    if sha256(root / "data/raw/olist_orders_dataset.csv") != RAW_SHA:
        raise ValueError("Ham veri hash'i değişti.")
    prior = json.loads(
        (root / "data/metadata/F03_analysis_manifest.json").read_text(encoding="utf-8")
    )
    for entry in prior["files"]:
        path = root / entry["relative_path"]
        if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"F03 kanıtı değişmiş: {path}")
    counts = {v: {"n": int(frame[v].count()), "zero": int(frame[v].eq(0).sum())} for v in VARIABLES}
    expected = {
        "interarrival_h": (76214, 420),
        "pre_carrier_h": (76215, 0),
        "transit_h": (76215, 5),
        "promised_h": (76215, 0),
    }
    if any((counts[v]["n"], counts[v]["zero"]) != expected[v] for v in VARIABLES):
        raise ValueError("F03 eğitim sayı/sıfır profiliyle uyuşmuyor.")
    rho = float(correlations(frame).query("variable_x == 'transit_h'").iloc[0].spearman_rho)
    lag1 = float(acf(frame.interarrival_h.dropna(), [1]).acf.iloc[0])
    hourly = calendar_counts(frame.purchase_timestamp, "h")
    lag24 = float(acf(hourly["count"], [24]).acf.iloc[0])
    full = hourly.loc[hourly.is_full_period, "count"].to_numpy(dtype=float)
    dispersion = float(np.var(full, ddof=1) / np.mean(full))
    ontime = float(frame.on_time.mean())
    reference = {
        "transit_promised_spearman": (rho, 0.5102888383982926),
        "arrival_lag1_acf": (lag1, 0.2756140182148506),
        "hourly_lag24_acf": (lag24, 0.6970681156891576),
        "hourly_variance_mean_ratio": (dispersion, 6.432071621197572),
        "on_time_rate": (ontime, 0.9234402676638457),
    }
    if any(abs(actual - reference_value) > 1e-6 for actual, reference_value in reference.values()):
        raise ValueError("F03 istatistiksel referansıyla uyuşmuyor.")
    return {"counts": counts, "recomputed": {k: v[0] for k, v in reference.items()}}


def _serialize_fits(fits: list[dict]) -> pd.DataFrame:
    rows = []
    for item in fits:
        row = item.copy()
        for key in ("parameter_names", "parameters", "fixed_parameters", "warnings"):
            row[key] = json.dumps(row[key], ensure_ascii=False, sort_keys=True, allow_nan=False)
        rows.append(row)
    return pd.DataFrame(rows)


def _empirical_tables(root: Path, frame: pd.DataFrame) -> tuple[Path, Path]:
    tables = []
    for variable in VARIABLES:
        tables.append(empirical_cdf(frame[variable].dropna()).assign(variable=variable))
    empirical_path = write_csv(root, "F04_empirical_cdf.csv", pd.concat(tables, ignore_index=True))
    pool_path = root / "data/processed/F04_joint_service_pool.csv"
    pool = frame[list(JOINT_COLUMNS)].copy()
    if pool.isna().any().any() or (pool < 0).any().any():
        raise ValueError("Ortak havuzda eksik/negatif süre var.")
    pool.insert(0, "joint_row_index_1_based", np.arange(1, len(pool) + 1))
    pool.to_csv(pool_path, index=False, float_format="%.17g", lineterminator="\n")
    return empirical_path, pool_path


def choose_models(fits: list[dict]) -> list[dict]:
    """Apply support, nominal GOF and dependence policy without using validation data."""
    selection = []
    for variable in VARIABLES:
        candidates = [
            f
            for f in fits
            if f["variable"] == variable
            and f["candidate"] != "normal"
            and f["fit_status"] == "SUCCESS"
            and f["test_status"] == "NOT_REJECTED"
        ]
        best = min(candidates, key=lambda f: f["aic"]) if candidates else None
        if variable == "interarrival_h":
            chosen = best["candidate"] if best else "empirical"
            reason = (
                "accepted support-compatible candidate, minimum AIC"
                if best
                else "all positive continuous mixed candidates rejected; exact empirical fallback"
            )
        else:
            chosen = "joint_empirical"
            reason = "observed transit-promised dependence; preserve historical triple"
        selection.append(
            {
                "variable": variable,
                "selected_model": chosen,
                "best_not_rejected_parametric": best["candidate"] if best else None,
                "reason": reason,
                "limitation": "training support only"
                if chosen.endswith("empirical")
                else "event/time dependence remains",
            }
        )
        for fit in fits:
            if fit["variable"] == variable and fit["candidate"] == chosen:
                fit["selection_status"] = "SELECTED"
    return selection


def run(root: Path) -> dict:
    """Fit all F04 candidates, test them, choose a model, and write artifacts."""
    from delivery_sim.distribution_plots import create_plots

    frame = read_training(root)
    prior = _check_prior_evidence(root, frame)
    source_hash = sha256(root / "data/processed/orders_train.csv")
    fits: list[dict] = []
    bin_tables: list[pd.DataFrame] = []
    tests: list[dict] = []
    quantiles: list[dict] = []
    for variable in VARIABLES:
        values = frame[variable].dropna().to_numpy(dtype=float)
        for family in FAMILIES:
            try:
                fit = fit_candidate(values, family)
                bins, result = chi_square_test(
                    values, family, fit["parameters"], fit["p0"], fit["free_parameter_count"]
                )
                bins.insert(0, "candidate", family)
                bins.insert(0, "variable", variable)
                bin_tables.append(bins)
                test = {"variable": variable, "candidate": family, **result}
                tests.append(test)
                fit["test_status"] = result["decision"]
                fit["selection_status"] = "NOT_SELECTED"
                fit["variable"] = variable
                fits.append(fit)
                empirical_q = np.quantile(values, [0.5, 0.9, 0.95, 0.99], method="linear")
                theoretical_q = mixed_ppf(
                    [0.5, 0.9, 0.95, 0.99], family, fit["parameters"], fit["p0"]
                )
                empirical_mean, empirical_sd = float(np.mean(values)), float(np.std(values, ddof=1))
                theoretical_mean, theoretical_sd = model_moments(
                    family, fit["parameters"], fit["p0"]
                )
                unique, frequency = np.unique(values, return_counts=True)
                empirical_right = np.cumsum(frequency) / len(values)
                empirical_left = (np.cumsum(frequency) - frequency) / len(values)
                theoretical_right = mixed_cdf(unique, family, fit["parameters"], fit["p0"])
                theoretical_left = mixed_cdf(
                    np.nextafter(unique, -np.inf), family, fit["parameters"], fit["p0"]
                )
                max_cdf_difference = float(
                    max(
                        np.max(abs(empirical_right - theoretical_right)),
                        np.max(abs(empirical_left - theoretical_left)),
                    )
                )
                for label, observed, modeled in zip(
                    ("p50", "p90", "p95", "p99"), empirical_q, theoretical_q, strict=True
                ):
                    quantiles.append(
                        {
                            "variable": variable,
                            "candidate": family,
                            "metric": label,
                            "observed": float(observed),
                            "theoretical": float(modeled),
                            "absolute_error": abs(float(modeled - observed)),
                            "relative_error": float((modeled - observed) / observed)
                            if observed
                            else None,
                            "max_cdf_difference": max_cdf_difference,
                        }
                    )
                for label, observed, modeled in (
                    ("mean", empirical_mean, theoretical_mean),
                    ("sample_std_vs_model_std", empirical_sd, theoretical_sd),
                ):
                    quantiles.append(
                        {
                            "variable": variable,
                            "candidate": family,
                            "metric": label,
                            "observed": observed,
                            "theoretical": modeled,
                            "absolute_error": abs(modeled - observed),
                            "relative_error": (modeled - observed) / observed if observed else None,
                            "max_cdf_difference": max_cdf_difference,
                        }
                    )
            except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
                fits.append(
                    {
                        "variable": variable,
                        "candidate": family,
                        "fitting_sample": "not_fitted",
                        "n": len(values),
                        "n_positive": int(np.count_nonzero(values > 0)),
                        "zero_count": int(np.count_nonzero(values == 0)),
                        "p0": float(np.mean(values == 0)),
                        "parameter_names": [],
                        "parameters": {},
                        "fixed_parameters": {},
                        "free_parameter_count": None,
                        "positive_log_likelihood": None,
                        "log_likelihood": None,
                        "aic": None,
                        "bic": None,
                        "negative_probability": None,
                        "fit_status": "FAILED",
                        "warnings": [str(exc)],
                        "comparison_group": "none",
                        "support": "unknown",
                        "inverse_cdf_method": "none",
                        "test_status": "NOT_APPLICABLE",
                        "selection_status": "NOT_SELECTED",
                    }
                )
                tests.append(
                    {
                        "variable": variable,
                        "candidate": family,
                        "n": len(values),
                        "initial_bins": None,
                        "final_bins": None,
                        "free_parameters": None,
                        "degrees_of_freedom": None,
                        "chi_square": None,
                        "critical_value": None,
                        "p_value": None,
                        "alpha": 0.05,
                        "decision": "NOT_APPLICABLE",
                        "assumptions": "not fitted",
                        "limitations": str(exc),
                        "merges": [],
                    }
                )
    for variable in VARIABLES:
        comparable = [f for f in fits if f["variable"] == variable and f["fit_status"] == "SUCCESS"]
        for group in {f["comparison_group"] for f in comparable}:
            peers = [f for f in comparable if f["comparison_group"] == group]
            minimum = min(f["aic"] for f in peers)
            for fit in peers:
                fit["delta_aic"] = fit["aic"] - minimum
        for fit in fits:
            if fit["variable"] == variable and "delta_aic" not in fit:
                fit["delta_aic"] = None
    selection = choose_models(fits)
    empirical_path, pool_path = _empirical_tables(root, frame)
    fit_df = _serialize_fits(fits)
    tests_df = pd.DataFrame(
        [{**item, "merges": json.dumps(item["merges"], sort_keys=True)} for item in tests]
    )
    bin_df = pd.concat(bin_tables, ignore_index=True) if bin_tables else pd.DataFrame()
    quantile_df = pd.DataFrame(quantiles)
    selection_df = pd.DataFrame(selection)
    paths = [
        write_csv(root, "distribution_fits.csv", fit_df),
        write_csv(root, "chi_square_bins.csv", bin_df),
        write_csv(root, "F04_chi_square_summary.csv", tests_df),
        write_csv(root, "F04_model_selection.csv", selection_df),
        write_csv(root, "F04_quantile_comparison.csv", quantile_df),
        empirical_path,
        pool_path,
    ]
    selected = {
        item["variable"]: {
            "model": item["selected_model"],
            "joint_index_column": "joint_row_index_1_based"
            if item["selected_model"] == "joint_empirical"
            else None,
        }
        for item in selection
    }
    config = {
        "schema_version": "F04-v1",
        "technical_spec_sha256": SPEC_SHA,
        "training_data_sha256": source_hash,
        "source_dataset_version": 2,
        "time_unit": "hours",
        "alpha": 0.05,
        "fitting_method": "individual MLE, positive loc=0",
        "candidate_results": fits,
        "selected_input_models": selected,
        "parameter_conventions": {
            "exponential": "scale=theta=1/rate, loc=0",
            "gamma": "shape=k, scale=theta=1/rate, loc=0",
            "lognormal": "mu=ln(scale), sigma=shape, loc=0",
            "weibull": "shape=k, scale=lambda, loc=0",
            "normal": "mu, sigma; comparison only",
        },
        "arrival_model": selected["interarrival_h"],
        "dependency_strategy": {
            "base": "joint_empirical_service_triple",
            "alternative": "independent_marginals_sensitivity_only",
            "columns": list(JOINT_COLUMNS),
            "same_row_index_for_all_three": True,
            "pool_relative_path": "data/processed/F04_joint_service_pool.csv",
            "pool_row_count": len(frame),
            "pool_sha256": sha256(pool_path),
            "index_rule": "j=ceil(N*U_pre_carrier), one-based",
        },
        "empirical_table_references": {
            "all_variables": {
                "path": "outputs/tables/F04_empirical_cdf.csv",
                "sha256": sha256(empirical_path),
                "row_count": len(pd.read_csv(empirical_path)),
            },
            "inverse_rule": "x_(ceil(N*U)), U in (0,1), one-based, no interpolation",
        },
        "zero_mass_policy": "exact p0=n0/n atom; positive conditional fit; p0 fixed 0 if no zero",
        "goodness_of_fit_policy": {
            "initial_conditional_bins": 15,
            "alpha": 0.05,
            "minimum_expected": 5,
            "merge_tie": "left",
            "p_values": "nominal asymptotic after individual MLE",
        },
        "sla_policy": "promised_h is calendar-day promise; on_time iff total_h<promised_h",
        "random_input_consumption_contract": {
            "uniforms_per_order": 4,
            "order": ["U_arrival", "U_pre_carrier", "U_transit", "U_promised"],
            "base_joint_row_uniform": "U_pre_carrier",
            "base_consumed_unused": ["U_transit", "U_promised"],
            "first_order_arrival_uniform": "consumed_not_applied",
        },
        "limitations": [
            "delivered-only cohort",
            "empirical pool cannot exceed observed maxima",
            "serial and calendar nonstationarity",
            "nominal chi-square p under MLE/bin estimation",
            "validation not used in selection",
        ],
    }
    config_path = root / "config/distributions.json"
    write_json(config_path, config)
    paths.append(config_path)
    plot_paths = create_plots(root, frame, fit_df, bin_df, tests_df, quantile_df, config)
    paths.extend(plot_paths)
    summary = {
        "training_data_sha256": EXPECTED_SHA,
        "sample_count": len(frame),
        "F03_recomputed": prior,
        "fits": fits,
        "chi_square": tests,
        "selected_models": selection,
        "bootstrap": {
            "status": "NOT_RUN",
            "planned_B": BOOTSTRAP_B,
            "planned_seed": BOOTSTRAP_SEED,
            "reason": (
                "four full-size refitted 199-replicate tests exceed F04 compute budget; "
                "nominal i.i.d. calibration cannot address observed time dependence"
            ),
        },
        "dependency_strategy": config["dependency_strategy"],
        "arrival_model": config["arrival_model"],
        "limitations": config["limitations"],
    }
    summary_path = root / "data/metadata/F04_distribution_summary.json"
    write_json(summary_path, summary)
    paths.append(summary_path)
    manifest = {"input_sha256": EXPECTED_SHA, "files": []}
    for path in sorted(paths):
        item = {
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        if path.suffix == ".csv":
            table = pd.read_csv(path)
            item.update(
                {
                    "columns": table.columns.tolist(),
                    "column_count": len(table.columns),
                    "row_count": len(table),
                }
            )
        manifest["files"].append(item)
    write_json(root / "data/metadata/F04_analysis_manifest.json", manifest)
    return summary


def main() -> int:
    """CLI entrypoint for F04 distribution fitting."""
    try:
        summary = run(Path(__file__).resolve().parents[2])
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"F04 HATA: {exc}")
        return 1
    print(f"F04 PASS: eğitim={summary['sample_count']}, aday={len(summary['fits'])}")
    return 0
