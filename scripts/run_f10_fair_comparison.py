"""Compare frozen M0/M1 on matched chronological folds and two schedules."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import t

from delivery_sim.improvement import (
    COLS,
    MODULUS,
    ROOT,
    available,
    ecdf_distance,
    sample_joint,
    save_csv,
    settings,
    sha256,
    states,
    statistics,
    training,
)

TABLES = ROOT / "outputs/tables"
CONFIG = ROOT / "config/f10_fair_comparison_v1.json"
METRICS = ("mean_total_h", "p90_total_h", "p95_total_h", "mean_transit_h",
           "mean_pre_h", "on_time_rate", "mean_late_h", "ecdf_d")
NAMES = ("F10_adil_model_karsilastirma.csv", "F10_adil_takvim_etkisi.csv",
         "F10_adil_tekrarlar.csv", "F10_adil_kapsam.csv")


def schedule(pool, start, end, n, repetitions, offset):
    """Apply the frozen F06 empirical gap rule to a fixed order count."""
    gaps = pool.purchase_timestamp.diff().dt.total_seconds().dropna().to_numpy()
    gaps = np.rint(gaps).astype(np.int64)
    if len(gaps) == 0 or (gaps < 0).any():
        raise ValueError("Invalid historical interarrival gaps")
    draws = states(n * repetitions, offset).reshape(repetitions, n)
    ranks = (len(gaps) * draws - 1) // MODULUS
    sampled = gaps[ranks]
    sampled[:, 0] = 0
    seconds = np.cumsum(sampled, axis=1)
    if (seconds[:, -1] <= 0).any():
        raise ValueError("Cannot rescale a zero-duration schedule")
    horizon = int((end-start).total_seconds())-1
    bounded = np.rint(seconds / seconds[:, -1, None] * horizon).astype(np.int64)
    return (pd.Series(start + pd.to_timedelta(seconds.ravel(), unit="s")),
            pd.Series(start + pd.to_timedelta(bounded.ravel(), unit="s")))


def measures(sample, observed):
    """Compute the requested statistics and the total-duration ECDF distance."""
    result = statistics(sample)
    a = np.rint(sample[:, :2]*3600).sum(axis=1)
    b = np.rint(observed[:, :2]*3600).sum(axis=1)
    result["ecdf_d"] = ecdf_distance(a, b)
    result["on_time_rate"] *= 100
    return {key: result[key] for key in METRICS}


def target(observed):
    """Return observed metrics in the same units as the errors."""
    result = statistics(observed)
    result["on_time_rate"] *= 100
    result["ecdf_d"] = 0.0
    return result


def interval(values):
    """Summarize paired replicate differences with a nominal t interval."""
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(t.ppf(.975, len(x)-1) * sd / np.sqrt(len(x)))
    return mean, sd, mean-half, mean+half


def main():
    """Run the fixed diagnostic without reading the held-out cohort."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace-diagnostic", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text("utf-8"))
    base = settings()
    selection = json.loads((ROOT / "data/metadata/F10I_selection.json").read_text("utf-8"))
    if sha256(ROOT / "data/processed/orders_train.csv") != selection["training_sha256"]:
        raise ValueError("Training input changed")
    if sha256(ROOT / "src/delivery_sim/improvement.py") != selection["model_code_sha256"]:
        raise ValueError("Frozen model implementation changed")
    if sha256(ROOT / "config/f10_improvement_v1.json") != selection["config_sha256"]:
        raise ValueError("Frozen model configuration changed")
    if cfg["replications"] != base["replications"] or cfg["service_stream_offset"] != 120000:
        raise ValueError("Frozen experiment contract changed")
    if not args.replace_diagnostic and any((TABLES / name).exists() for name in NAMES):
        raise ValueError("Comparison outputs already exist")
    train = training()
    final = pd.Timestamp(base["final_cutoff"])
    service_offset = cfg["service_stream_offset"]
    arrival_offset = cfg["arrival_stream_offset"]
    original = pd.read_csv(TABLES / "F10I_internal_metrics.csv").set_index(
        ["fold", "model", "metric"])
    summaries, effects, repeats, coverage = [], [], [], []
    for fold, (start, end) in enumerate(base["folds"]):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pool = available(train, start)
        past = train.loc[train.purchase_timestamp < start]
        pending = past.loc[past.delivery_timestamp >= start]
        window = train.loc[(train.purchase_timestamp >= start) & (train.purchase_timestamp < end)]
        valid = window.loc[window.delivery_timestamp < final].reset_index(drop=True)
        excluded = window.loc[window.delivery_timestamp >= final]
        n, reps = len(valid), cfg["replications"]
        if not n or pool.empty:
            raise ValueError("Empty fold")
        draws = states(n*reps, service_offset)
        generated, bounded = schedule(pool, start, end, n, reps, arrival_offset)
        if not ((bounded >= start) & (bounded < end)).all():
            raise ValueError("Bounded schedule escaped the fold")
        observed_dates = pd.Series(np.tile(valid.purchase_timestamp.to_numpy(), reps))
        service_offset += n*reps
        arrival_offset += n*reps
        observed = valid[list(COLS)].to_numpy(dtype=float)
        truth = target(observed)
        coverage.append({
            "fold": fold+1, "start": str(start), "end": str(end), "past_orders": len(past),
            "available_orders": len(pool), "pending_at_origin": len(pending),
            "available_mean_h": pool.total_h.mean(),
            "pending_eventual_mean_h": pending.total_h.mean(),
            "window_orders": len(window), "evaluated_orders": n,
            "excluded_at_final": len(excluded),
            "evaluated_mean_h": valid.total_h.mean(),
            "excluded_eventual_mean_h": excluded.total_h.mean(),
            "generated_queries": len(generated),
            "generated_outside_fold": int((generated >= end).sum()),
            "bounded_outside_fold": int((bounded >= end).sum()),
            "generated_first": str(generated.min()), "generated_last": str(generated.max()),
            "observed_quarter_counts": json.dumps(
                observed_dates.dt.quarter.value_counts().sort_index().to_dict(), sort_keys=True),
            "generated_quarter_counts": json.dumps(generated.dt.quarter.value_counts().sort_index()
                                                  .to_dict(), sort_keys=True),
            "bounded_quarter_counts": json.dumps(bounded.dt.quarter.value_counts().sort_index()
                                                .to_dict(), sort_keys=True),
        })
        samples = {
            "m0_observed": sample_joint("M0", pool, observed_dates, draws, start, base),
            "m1_observed": sample_joint("M1", pool, observed_dates, draws, start, base),
            "m1_generated": sample_joint("M1", pool, generated, draws, start, base),
            "m1_bounded": sample_joint("M1", pool, bounded, draws, start, base),
        }
        samples["m0_generated"] = samples["m0_observed"]
        samples["m0_bounded"] = samples["m0_observed"]
        pooled = {arm: measures(values, observed) for arm, values in samples.items()}
        for arm, model in (("m0_observed", "M0"), ("m1_observed", "M1")):
            for metric in METRICS:
                value = pooled[arm][metric] / (100 if metric == "on_time_rate" else 1)
                if not np.isclose(value, original.loc[(fold, model, metric), "simulated"],
                                  rtol=1e-9, atol=1e-8):
                    raise ValueError(f"Frozen F10I mismatch: {fold} {model} {metric}")
        per_run = {arm: [] for arm in samples}
        for arm, values in samples.items():
            for block in values.reshape(reps, n, 3):
                per_run[arm].append(measures(block, observed))
        for metric in METRICS:
            unit = "pp" if metric == "on_time_rate" else "D" if metric == "ecdf_d" else "hours"
            errors = {}
            for arm in samples:
                errors[arm] = np.array([abs(row[metric]-truth[metric]) for row in per_run[arm]])
            for schedule_name in cfg["schedules"]:
                a, b = "m0_"+schedule_name, "m1_"+schedule_name
                delta = errors[a]-errors[b]
                mean, sd, low, high = interval(delta)
                e0, e1 = abs(pooled[a][metric]-truth[metric]), abs(pooled[b][metric]-truth[metric])
                summaries.append({
                    "fold": fold+1, "schedule": schedule_name, "metric": metric, "unit": unit,
                    "observed": truth[metric], "m0": pooled[a][metric], "m1": pooled[b][metric],
                    "m0_abs_error": e0, "m1_abs_error": e1, "pooled_gain": e0-e1,
                    "m0_relative_error_pct": 100*e0/abs(truth[metric])
                    if unit == "hours" and truth[metric] else None,
                    "m1_relative_error_pct": 100*e1/abs(truth[metric])
                    if unit == "hours" and truth[metric] else None,
                    "paired_gain_mean": mean, "paired_gain_sd": sd, "ci95_low": low,
                    "ci95_high": high, "m1_better_repeats": int((delta > 0).sum()), "n": reps,
                })
            for control in ("generated", "bounded"):
                schedule_gain = errors["m1_"+control]-errors["m1_observed"]
                interaction = ((errors["m0_observed"]-errors["m1_observed"]) -
                               (errors["m0_"+control]-errors["m1_"+control]))
                if not np.allclose(schedule_gain, interaction, rtol=1e-9, atol=1e-8):
                    raise ValueError("M0 schedule invariance failed")
                mean, sd, low, high = interval(schedule_gain)
                pooled_gain = (abs(pooled["m1_"+control][metric]-truth[metric]) -
                               abs(pooled["m1_observed"][metric]-truth[metric]))
                effects.append({"fold": fold+1, "metric": metric, "unit": unit, "control": control,
                                "pooled_schedule_gain_m1": pooled_gain,
                                "paired_schedule_gain_mean": mean, "paired_schedule_gain_sd": sd,
                                "ci95_low": low, "ci95_high": high, "n": reps})
            for repeat in range(reps):
                repeats.append({"fold": fold+1, "repeat": repeat, "metric": metric, "unit": unit,
                                "observed": truth[metric],
                                **{arm: per_run[arm][repeat][metric] for arm in samples}})
        print(f"Completed fold {fold+1}", flush=True)
    for name, rows in zip(NAMES, (summaries, effects, repeats, coverage), strict=True):
        save_csv(name, pd.DataFrame(rows))
    print("F10 fair comparison completed")


if __name__ == "__main__":
    main()
