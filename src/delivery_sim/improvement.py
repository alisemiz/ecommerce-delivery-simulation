"""Chronological, joint empirical model comparison for F10I-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/f10_improvement_v1.json"
META = ROOT / "data/metadata"
TABLES = ROOT / "outputs/tables"
MODELS = ("M0", "M1", "M2", "M3")
COLS = ("pre_carrier_h", "transit_h", "promised_h")
MODULUS = 2147483647


def sha256(path: Path) -> str:
    """Hash a local file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def settings() -> dict:
    """Load the predeclared experiment policy."""
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def save_json(path: Path, value: dict) -> None:
    """Write portable, finite JSON."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )


def save_csv(name: str, frame: pd.DataFrame) -> None:
    """Write an aggregate table with stable precision."""
    frame.to_csv(TABLES / name, index=False, encoding="utf-8", float_format="%.17g",
                 lineterminator="\n")


def training() -> pd.DataFrame:
    """Read only the frozen F02 training cohort for model selection."""
    frame = pd.read_csv(ROOT / "data/processed/orders_train.csv",
                        parse_dates=["purchase_timestamp", "delivery_timestamp"])
    if len(frame) != 76215 or not frame.order_id.is_unique or not frame.split.eq("train").all():
        raise ValueError("Invalid F02 training cohort")
    if not frame.purchase_timestamp.is_monotonic_increasing:
        raise ValueError("Training cohort is not chronological")
    return frame


def states(n: int, offset: int) -> np.ndarray:
    """Generate a fixed Park–Miller stream starting after the specified offset."""
    state = pow(16807, offset, MODULUS)
    values = np.empty(n, dtype=np.int64)
    for i in range(n):
        state = state * 16807 % MODULUS
        values[i] = state
    return values


def available(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Exclude labels not yet observed at the forecast origin."""
    return frame.loc[(frame.purchase_timestamp < cutoff) &
                     (frame.delivery_timestamp < cutoff)].reset_index(drop=True)


def sample_joint(
    model: str, pool: pd.DataFrame, query: pd.Series, draws: np.ndarray,
    cutoff: pd.Timestamp, cfg: dict,
) -> np.ndarray:
    """Sample complete historical triples using common integer LCG states."""
    if model not in MODELS or len(pool) == 0 or len(query) != len(draws):
        raise ValueError("Invalid model, pool or query")
    if np.any((draws <= 0) | (draws >= MODULUS)):
        raise ValueError("Invalid uniform states")
    values = pool[list(COLS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid service triple")
    if model == "M0":
        return values[(len(pool) * draws - 1) // MODULUS]
    if model == "M3":
        age = (cutoff - pool.purchase_timestamp).dt.total_seconds().to_numpy() / 86400
        if np.any(age < 0):
            raise ValueError("Future observation in weighted pool")
        weights = np.exp2(-age / cfg["half_life_days"])
        cdf = np.cumsum(weights)
        indices = np.searchsorted(cdf, draws / MODULUS * cdf[-1], side="left")
        return values[indices]

    if model == "M1":
        historical = pool.purchase_timestamp.dt.quarter.to_numpy()
        requested = query.dt.quarter.to_numpy()
        historical_fallback = requested_fallback = None
    else:
        historical = (pool.purchase_timestamp.dt.dayofweek * 4 +
                      pool.purchase_timestamp.dt.hour // 6).to_numpy()
        requested = (query.dt.dayofweek * 4 + query.dt.hour // 6).to_numpy()
        historical_fallback = (pool.purchase_timestamp.dt.dayofweek >= 5).to_numpy()
        requested_fallback = (query.dt.dayofweek >= 5).to_numpy()
    chosen = np.empty(len(draws), dtype=np.int64)
    for group in np.unique(requested):
        mask = requested == group
        candidates = np.flatnonzero(historical == group)
        if len(candidates) < cfg["minimum_group_size"] and model == "M2":
            fallback = requested_fallback[mask][0]
            candidates = np.flatnonzero(historical_fallback == fallback)
        if len(candidates) < cfg["minimum_group_size"]:
            candidates = np.arange(len(pool))
        chosen[mask] = candidates[(len(candidates) * draws[mask] - 1) // MODULUS]
    return values[chosen]


def ecdf_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the two-sample empirical CDF supremum including ties."""
    a, b = np.sort(a), np.sort(b)
    grid = np.unique(np.concatenate((a, b)))
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) -
                               np.searchsorted(b, grid, side="right") / len(b))))


def statistics(triples: np.ndarray) -> dict[str, float]:
    """Calculate order-weighted metrics with canonical second-based SLA."""
    seconds = np.rint(triples * 3600).astype(np.int64)
    total = seconds[:, 0] + seconds[:, 1]
    difference = total - seconds[:, 2]
    hours = total / 3600
    return {
        "mean_total_h": float(hours.mean()),
        "median_total_h": float(np.quantile(hours, .5)),
        "p90_total_h": float(np.quantile(hours, .9)),
        "p95_total_h": float(np.quantile(hours, .95)),
        "mean_pre_h": float(seconds[:, 0].mean() / 3600),
        "mean_transit_h": float(seconds[:, 1].mean() / 3600),
        "mean_late_h": float(np.maximum(difference, 0).mean() / 3600),
        "on_time_rate": float((difference < 0).mean()),
    }


def compare(sample: np.ndarray, observed: np.ndarray, cfg: dict) -> list[dict]:
    """Return common metric errors and predeclared normalized score terms."""
    simulated_stats, observed_stats = statistics(sample), statistics(observed)
    sim_total = np.rint(sample[:, :2] * 3600).sum(axis=1) / 3600
    obs_total = np.rint(observed[:, :2] * 3600).sum(axis=1) / 3600
    simulated_stats["ecdf_d"] = ecdf_distance(sim_total, obs_total)
    observed_stats["ecdf_d"] = 0.0
    rows = []
    for metric in cfg["metrics"]:
        sim, obs = simulated_stats[metric], observed_stats[metric]
        absolute = abs(sim - obs)
        relative = absolute / abs(obs) * 100 if obs != 0 else None
        if metric == "ecdf_d":
            score = absolute / cfg["ecdf_error_scale"]
        elif metric == "on_time_rate":
            score = absolute * 100 / cfg["rate_error_scale_pp"]
        else:
            score = (absolute / max(abs(obs), cfg["duration_denominator_floor_h"]) * 100 /
                     cfg["duration_error_scale_pct"])
        rows.append({"metric": metric, "simulated": sim, "observed": obs,
                     "absolute_difference": absolute, "relative_error_pct": relative,
                     "score_term": score})
    return rows


def select_models() -> dict:
    """Run all chronological folds using training data only and freeze selection."""
    cfg, train = settings(), training()
    final_cutoff = pd.Timestamp(cfg["final_cutoff"])
    rows, coverage = [], []
    offset = cfg["lcg"]["offset"]
    for fold, (start, end) in enumerate(cfg["folds"]):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pool = available(train, start)
        validation = train.loc[(train.purchase_timestamp >= start) & (train.purchase_timestamp < end) &
                               (train.delivery_timestamp < final_cutoff)].reset_index(drop=True)
        if pool.empty or validation.empty:
            raise ValueError("Empty chronological fold")
        n = len(validation) * cfg["replications"]
        draws = states(n, offset)
        offset += n
        query = pd.Series(np.tile(validation.purchase_timestamp.to_numpy(), cfg["replications"]))
        observed = validation[list(COLS)].to_numpy(dtype=float)
        coverage.append({"fold": fold, "cutoff": str(start), "end": str(end),
                         "available_train": len(pool), "evaluation_orders": len(validation),
                         "stream_end_offset": offset})
        for model in MODELS:
            sample = sample_joint(model, pool, query, draws, start, cfg)
            rows.extend({"fold": fold, "model": model, **row}
                        for row in compare(sample, observed, cfg))
    detail = pd.DataFrame(rows)
    fold_scores = detail.groupby(["model", "fold"], sort=True).score_term.mean().reset_index()
    scores = []
    for model in MODELS:
        x = fold_scores.loc[fold_scores.model == model, "score_term"]
        scores.append({"model": model, "mean_score": x.mean(), "fold_sd": x.std(ddof=1),
                       "selection_score": x.mean() + cfg["stability_penalty"] * x.std(ddof=1)})
    ranking = pd.DataFrame(scores)
    best = ranking.selection_score.min()
    eligible = set(ranking.loc[ranking.selection_score <= best * (1 + cfg["near_tie_fraction"]),
                               "model"])
    chosen = next(m for m in cfg["tie_order"] if m in eligible)
    save_csv("F10I_internal_metrics.csv", detail)
    save_csv("F10I_internal_fold_scores.csv", fold_scores)
    save_csv("model_aday_karsilastirma.csv", ranking)
    save_csv("F10I_fold_coverage.csv", pd.DataFrame(coverage))
    frozen = {
        "version": cfg["version"], "selected": chosen, "config_sha256": sha256(CONFIG),
        "training_sha256": sha256(ROOT / "data/processed/orders_train.csv"),
        "model_code_sha256": sha256(Path(__file__)), "stream_end_offset": offset,
        "final_available_train": len(available(train, final_cutoff)),
        "selection_rule": cfg["selection"], "external_data_used": False,
        "artifacts": {name: sha256(TABLES / name) for name in (
            "F10I_internal_metrics.csv", "F10I_internal_fold_scores.csv",
            "model_aday_karsilastirma.csv", "F10I_fold_coverage.csv")},
    }
    save_json(META / "F10I_selection.json", frozen)
    return frozen
