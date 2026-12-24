"""F10 analysis of frozen simulation runs and the untouched held-out cohort."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

SCENARIOS = ("S0", "S1", "S2", "S3")
METRICS = (
    "mean_total_h",
    "median_total_h",
    "sample_std_total_h",
    "p90_total_h",
    "p95_total_h",
    "p99_total_h",
    "mean_pre_h",
    "mean_transit_h",
    "mean_late_h",
    "mean_late_among_late_orders_h",
    "on_time_rate",
    "late_order_rate",
    "mean_wip",
    "max_wip",
    "end_time_h",
    "throughput_orders_per_hour",
)
RATE_METRICS = {"on_time_rate", "late_order_rate"}
TARGETS = {
    "mean_total_h": ("relative_pct", 15.0),
    "p90_total_h": ("relative_pct", 15.0),
    "on_time_rate": ("absolute_pp", 5.0),
}


def unit(metric: str) -> str:
    """Return the units used in the source KPI table."""
    if metric in RATE_METRICS:
        return "fraction"
    if metric.endswith("_h"):
        return "hours"
    if metric == "throughput_orders_per_hour":
        return "orders/hour"
    return "orders"


def safe_percent(change: float, baseline: float) -> float | None:
    """Return signed percentage change, or NA for a zero denominator."""
    return 100 * change / abs(baseline) if baseline != 0 else None


def interval(values) -> dict:
    """Compute a nominal two-sided 95% Student t interval over replications."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    mean = float(np.mean(a)) if n else None
    sd = float(np.std(a, ddof=1)) if n >= 2 else None
    se = sd / np.sqrt(n) if sd is not None else None
    margin = float(t.ppf(0.975, n - 1) * se) if se is not None else None
    return {
        "n": n,
        "mean": mean,
        "sample_sd": sd,
        "standard_error": se,
        "ci_lower": mean - margin if margin is not None else None,
        "ci_upper": mean + margin if margin is not None else None,
    }


def validate_cohorts(train: pd.DataFrame, held: pd.DataFrame) -> dict:
    """Check frozen cohort sizes, identity isolation and chronological separation."""
    if (len(train), len(held)) != (76215, 19054):
        raise ValueError("Unexpected train/held-out counts")
    for frame, label in ((train, "train"), (held, "validation")):
        if not frame["split"].eq(label).all() or not frame["in_analysis_window"].all():
            raise ValueError(f"Invalid {label} labels")
        if frame["order_id"].isna().any() or frame["order_id"].duplicated().any():
            raise ValueError(f"Invalid {label} identities")
        if not frame["purchase_timestamp"].is_monotonic_increasing:
            raise ValueError(f"Unsorted {label} timestamps")
    overlap = len(set(train.order_id) & set(held.order_id))
    if overlap or train.purchase_timestamp.max() >= held.purchase_timestamp.min():
        raise ValueError("Train/held-out leakage or chronological overlap")
    return {
        "train_count": len(train),
        "held_out_count": len(held),
        "id_overlap": overlap,
        "train_last": str(train.purchase_timestamp.max()),
        "held_out_first": str(held.purchase_timestamp.min()),
    }


def load_data(root: Path):
    """Read existing data without altering the frozen model or cohorts."""
    dates = ["purchase_timestamp"]
    train = pd.read_csv(root / "data/processed/orders_train.csv", parse_dates=dates)
    held = pd.read_csv(root / "data/processed/orders_validation.csv", parse_dates=dates)
    isolation = validate_cohorts(train, held)
    results = pd.read_csv(root / "outputs/tables/simulation_results.csv")
    reps = pd.read_csv(root / "outputs/tables/F07_replication_kpis.csv")
    if len(results) != 120000 or len(reps) != 120:
        raise ValueError("Incomplete F07 experiment")
    if results.duplicated(["scenario_id", "repeat_id", "sim_id"]).any():
        raise ValueError("Duplicate simulation order")
    counts = results.groupby(["scenario_id", "repeat_id"]).size()
    expected = pd.MultiIndex.from_product([SCENARIOS, range(30)])
    if not counts.index.equals(expected) or not counts.eq(1000).all():
        raise ValueError("Unexpected scenario/replication coverage")
    if reps.duplicated(["scenario_id", "repeat_id"]).any():
        raise ValueError("Duplicate replication KPI")
    std = results.groupby(["scenario_id", "repeat_id"])["total_h"].std(ddof=1)
    reps = reps.set_index(["scenario_id", "repeat_id"])
    if not reps.index.sort_values().equals(expected):
        raise ValueError("Replication KPI keys differ")
    reps["sample_std_total_h"] = std
    return results, reps.sort_index().reset_index(), held, isolation


def scenario_summary(results: pd.DataFrame, reps: pd.DataFrame) -> pd.DataFrame:
    """Keep pooled order statistics separate from means of replication statistics."""
    rows = []
    for scenario in SCENARIOS:
        orders = results.loc[results.scenario_id == scenario]
        runs = reps.loc[reps.scenario_id == scenario]
        late = orders.loc[orders.on_time == 0, "late_h"]
        total = orders.total_h
        row = {
            "scenario_id": scenario,
            "replications": len(runs),
            "order_count": len(orders),
            "completed_count": int(runs.orders_delivered.sum()),
            "outstanding_count": int(runs.outstanding_orders.sum()),
            "mean_total_h": total.mean(),
            "median_total_h": total.median(),
            "sample_std_total_h": total.std(ddof=1),
            "p90_total_h": total.quantile(0.90),
            "p95_total_h": total.quantile(0.95),
            "p99_total_h": total.quantile(0.99),
            "mean_pre_h": orders.pre_h.mean(),
            "mean_transit_h": orders.transit_h.mean(),
            "mean_late_h": orders.late_h.mean(),
            "mean_late_among_late_orders_h": late.mean() if len(late) else None,
            "on_time_rate": orders.on_time.mean(),
            "late_order_rate": 1 - orders.on_time.mean(),
            "on_time_count": int(orders.on_time.sum()),
            "late_order_count": len(late),
            "positive_lateness_count": int(orders.late_h.gt(0).sum()),
            "mean_wip": runs.mean_wip.mean(),
            "max_wip": int(runs.max_wip.max()),
            "mean_max_wip": runs.max_wip.mean(),
            "mean_end_time_h": runs.end_time_h.mean(),
            "mean_throughput_orders_per_hour": runs.throughput_orders_per_hour.mean(),
            "mean_of_replication_p90_h": runs.p90_total_h.mean(),
            "mean_of_replication_p95_h": runs.p95_total_h.mean(),
            "mean_of_replication_std_total_h": runs.sample_std_total_h.mean(),
        }
        for field in (
            "mean_total_h",
            "median_total_h",
            "p90_total_h",
            "p95_total_h",
            "p99_total_h",
            "mean_pre_h",
            "mean_transit_h",
            "mean_late_h",
            "mean_late_among_late_orders_h",
            "mean_end_time_h",
        ):
            row[field.replace("_h", "_days")] = row[field] / 24
        rows.append(row)
    return pd.DataFrame(rows)


def confidence_intervals(reps: pd.DataFrame) -> pd.DataFrame:
    """Compute intervals using 30 replication-level observations per scenario."""
    return pd.DataFrame(
        [
            {
                "scenario_id": s,
                "metric": m,
                "unit": unit(m),
                **interval(reps.loc[reps.scenario_id == s, m]),
            }
            for s in SCENARIOS
            for m in METRICS
        ]
    )


def paired_comparisons(reps: pd.DataFrame) -> pd.DataFrame:
    """Compare scenarios on matched repeat IDs using common random numbers."""
    base = reps.loc[reps.scenario_id == "S0"].set_index("repeat_id").sort_index()
    rows = []
    for s in SCENARIOS[1:]:
        other = reps.loc[reps.scenario_id == s].set_index("repeat_id").sort_index()
        if not base.index.equals(other.index):
            raise ValueError("Unmatched replication IDs")
        for m in METRICS:
            difference = other[m] - base[m]
            stats = interval(difference)
            baseline = float(base[m].mean())
            mean = stats["mean"]
            rows.append(
                {
                    "scenario_id": s,
                    "baseline_id": "S0",
                    "metric": m,
                    "unit": unit(m),
                    "n": stats["n"],
                    "baseline_mean": baseline,
                    "scenario_mean": float(other[m].mean()),
                    "mean_difference": mean,
                    "absolute_mean_difference": abs(mean) if mean is not None else None,
                    "mean_absolute_paired_difference": float(difference.abs().mean()),
                    "percent_change": safe_percent(mean, baseline) if mean is not None else None,
                    "difference_sample_sd": stats["sample_sd"],
                    "difference_standard_error": stats["standard_error"],
                    "difference_ci_lower": stats["ci_lower"],
                    "difference_ci_upper": stats["ci_upper"],
                    "mean_difference_pp": mean * 100 if m in RATE_METRICS else None,
                }
            )
    return pd.DataFrame(rows)


def validation_metrics(results: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """Compare pooled S0 orders with real held-out orders without refitting."""
    s0 = results.loc[results.scenario_id == "S0"]
    sim_gap = s0.loc[s0.order_index > 1, "gap_h"]
    obs_gap = held.interarrival_h.dropna()
    pairs = {
        "mean_total_h": (s0.total_h.mean(), held.total_h.mean()),
        "median_total_h": (s0.total_h.median(), held.total_h.median()),
        "p90_total_h": (s0.total_h.quantile(0.9), held.total_h.quantile(0.9)),
        "p95_total_h": (s0.total_h.quantile(0.95), held.total_h.quantile(0.95)),
        "mean_pre_h": (s0.pre_h.mean(), held.pre_carrier_h.mean()),
        "mean_transit_h": (s0.transit_h.mean(), held.transit_h.mean()),
        "on_time_rate": (s0.on_time.mean(), held.on_time.mean()),
        "mean_late_h": (s0.late_h.mean(), held.late_h.mean()),
        "mean_interarrival_h": (sim_gap.mean(), obs_gap.mean()),
        "median_interarrival_h": (sim_gap.median(), obs_gap.median()),
        "p90_interarrival_h": (sim_gap.quantile(0.9), obs_gap.quantile(0.9)),
        "p95_interarrival_h": (sim_gap.quantile(0.95), obs_gap.quantile(0.95)),
        "zero_interarrival_rate": (sim_gap.eq(0).mean(), obs_gap.eq(0).mean()),
    }
    rows = []
    for metric, (sim, obs) in pairs.items():
        rate = metric.endswith("_rate")
        diff = float(sim - obs)
        relative = safe_percent(abs(diff), float(obs))
        absolute = abs(diff) * (100 if rate else 1)
        target_kind, limit = TARGETS.get(metric, (None, None))
        error = relative if target_kind == "relative_pct" else absolute
        status = (
            "NOT_TARGETED"
            if limit is None
            else "NA"
            if error is None
            else "PASS"
            if error <= limit or math.isclose(error, limit, rel_tol=1e-12, abs_tol=1e-12)
            else "FAIL"
        )
        rows.append(
            {
                "metric": metric,
                "unit": "fraction" if rate else "hours",
                "simulated": sim,
                "observed": obs,
                "signed_difference": diff,
                "absolute_difference": absolute,
                "difference_unit": "percentage_points" if rate else "hours",
                "relative_error_pct": relative,
                "target_kind": target_kind,
                "target_limit": limit,
                "target_status": status,
            }
        )
    return pd.DataFrame(rows)


def write_table(root: Path, name: str, frame: pd.DataFrame) -> None:
    """Write a portable, Excel-readable UTF-8 aggregate table."""
    folder = root / "outputs/tables"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / name, index=False, float_format="%.17g", na_rep="", lineterminator="\n")


def write_json(path: Path, value: dict) -> None:
    """Write finite UTF-8 JSON."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
