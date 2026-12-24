"""Audit frozen F10I-M4 comparisons without fitting or changing results."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from verify_f10i_m4 import COLS, METRICS, independent_metrics, independent_sample, stream

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"


def digest(values):
    """Hash an ordered array for a compact comparison record."""
    return hashlib.sha256(values.tobytes()).hexdigest()


def scores(sim, obs):
    """Apply the preregistered normalization to independently calculated metrics."""
    diff = np.abs(sim - obs)
    result = diff / np.maximum(np.abs(obs), 1) * 100 / 15
    result[7] = diff[7] * 100 / 5
    result[8] = diff[8] / 0.1
    return result


def main():
    """Reconstruct shared streams, verify frozen rows, and print audit aggregates."""
    cfg = json.loads((ROOT / "config/f10_improvement_v1.json").read_text("utf-8"))
    train = pd.read_csv(
        ROOT / "data/processed/orders_train.csv",
        parse_dates=["purchase_timestamp", "delivery_timestamp"],
    )
    held = pd.read_csv(
        ROOT / "data/processed/orders_validation.csv",
        parse_dates=["purchase_timestamp", "delivery_timestamp"],
    )
    orders = pd.read_csv(
        ROOT / "data/raw/olist_orders_dataset.csv",
        usecols=["order_id", "customer_id", "order_purchase_timestamp",
                 "order_delivered_customer_date"],
        parse_dates=["order_purchase_timestamp", "order_delivered_customer_date"],
    )
    customers = pd.read_csv(
        ROOT / "data/raw/olist_customers_dataset.csv", usecols=["customer_id", "customer_state"]
    )
    joined = orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
    if not joined.order_id.is_unique or len(joined) != len(orders):
        raise ValueError("Invalid order mapping")
    train["customer_state"] = train.order_id.map(
        joined.set_index("order_id").customer_state
    ).fillna("UNKNOWN")
    if not train.order_id.is_unique or not held.order_id.is_unique:
        raise ValueError("Duplicate order IDs")
    if set(train.order_id) & set(held.order_id):
        raise ValueError("Training and holdout overlap")
    raw_held = orders.set_index("order_id").loc[held.order_id]
    if not (np.array_equal(raw_held.order_purchase_timestamp, held.purchase_timestamp)
            and np.array_equal(raw_held.order_delivered_customer_date, held.delivery_timestamp)):
        raise ValueError("Holdout timestamps differ from raw source")
    saved = pd.read_csv(TABLES / "F10I_M4_model_comparison.csv").set_index(
        ["fold", "model", "metric"]
    )
    old = pd.read_csv(TABLES / "F10I_internal_metrics.csv").set_index(["fold", "model", "metric"])
    final = pd.Timestamp(cfg["final_cutoff"])
    offset = cfg["lcg"]["offset"]
    folds = []
    for fold, (start, end) in enumerate(cfg["folds"]):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        past = train.loc[train.purchase_timestamp < start]
        pool = past.loc[past.delivery_timestamp < start]
        pending = past.loc[past.delivery_timestamp >= start]
        window = train.loc[(train.purchase_timestamp >= start) & (train.purchase_timestamp < end)]
        valid = window.loc[window.delivery_timestamp < final]
        excluded = window.loc[window.delivery_timestamp >= final]
        query = pd.concat([valid[["purchase_timestamp", "customer_state"]]] * 30, ignore_index=True)
        draws = stream(len(query), offset)
        observed = valid[COLS].to_numpy(dtype=float)
        observed_tiled = np.tile(observed, (30, 1))
        # Repetition preserves the ECDF and means, but linear quantile ranks can shift.
        _, obs_original = independent_metrics(observed, observed)
        _, obs_tiled = independent_metrics(observed_tiled, observed_tiled)
        result = {
            "fold": fold + 1, "start": str(start), "end": str(end),
            "past": len(past), "available": len(pool), "pending": len(pending),
            "window": len(window), "evaluated": len(valid), "excluded": len(excluded),
            "available_mean_h": float(pool.total_h.mean()),
            "pending_eventual_mean_h": float(pending.total_h.mean()),
            "evaluated_mean_h": float(valid.total_h.mean()),
            "excluded_eventual_mean_h": float(excluded.total_h.mean()) if len(excluded) else None,
            "offset": offset, "draws": len(draws),
            "ordered_ids_sha256": digest(valid.order_id.to_numpy(dtype="S32")),
            "lcg_sha256": digest(draws.astype("<i8")),
            "models": {},
        }
        repeat_errors = {}
        for model in ("M0", "M1", "M4"):
            sample = independent_sample(model, pool, query, draws)
            total = np.rint(sample[:, :2] * 3600).sum(axis=1) / 3600
            repeat_errors[model] = np.abs(total.reshape(30, -1).mean(axis=1) - valid.total_h.mean())
            sim, _ = independent_metrics(sample, observed)
            pooled_scores = scores(sim, obs_tiled)
            unique_scores = scores(sim, obs_original)
            rows = saved.loc[(fold, model)].loc[METRICS]
            if not np.allclose(
                np.column_stack([sim, obs_tiled, np.abs(sim - obs_tiled), pooled_scores]),
                rows[["simulated", "observed", "absolute_difference", "score_term"]].to_numpy(),
                atol=1e-8, rtol=1e-9,
            ):
                raise AssertionError(f"Frozen comparison differs for {fold=} {model=}")
            if model != "M4":
                rows_old = old.loc[(fold, model)].loc[METRICS]
                if not np.allclose(unique_scores, rows_old.score_term, atol=1e-8, rtol=1e-9):
                    raise AssertionError(f"Earlier comparison differs for {fold=} {model=}")
            result["models"][model] = {
                "score_tiled": float(pooled_scores.mean()),
                "score_unique": float(unique_scores.mean()),
                "absolute_errors": dict(
                    zip(METRICS, np.abs(sim - obs_tiled).tolist(), strict=True)
                ),
                "mean_sim_h": float(sim[0]),
            }
        result["paired_mean_gain"] = {}
        for baseline in ("M0", "M1"):
            gain = repeat_errors[baseline] - repeat_errors["M4"]
            half_width = t.ppf(0.975, 29) * gain.std(ddof=1) / np.sqrt(30)
            result["paired_mean_gain"][baseline] = {
                "mean": float(gain.mean()), "lower": float(gain.mean() - half_width),
                "upper": float(gain.mean() + half_width),
            }
        folds.append(result)
        offset += len(draws)
    seconds = (held.delivery_timestamp - held.purchase_timestamp).dt.total_seconds().astype("int64")
    ordered = pd.DataFrame({"seconds": seconds, "order_id": held.order_id}).sort_values(
        ["seconds", "order_id"]
    ).reset_index(drop=True)
    quantiles = []
    for repeats in (1, 30):
        h = (len(held) * repeats - 1) * 0.9
        low, high = int(np.floor(h)), int(np.ceil(h))
        a, b = ordered.iloc[low // repeats], ordered.iloc[high // repeats]
        quantiles.append({
            "repeats": repeats, "n": len(held) * repeats, "rank_zero_based": h,
            "original_indices": [low // repeats, high // repeats],
            "seconds": [int(a.seconds), int(b.seconds)],
            "ids": [a.order_id, b.order_id],
            "p90_h": float((a.seconds + (h - low) * (b.seconds - a.seconds)) / 3600),
        })
    final_past = train.loc[train.purchase_timestamp < final]
    final_available = final_past.loc[final_past.delivery_timestamp < final]
    final_pending = final_past.loc[final_past.delivery_timestamp >= final]
    final_scope = {
        "past": len(final_past), "available": len(final_available), "pending": len(final_pending),
        "all_mean_h": float(final_past.total_h.mean()),
        "available_mean_h": float(final_available.total_h.mean()),
        "pending_eventual_mean_h": float(final_pending.total_h.mean()),
        "all_p90_h": float(final_past.total_h.quantile(0.9)),
        "available_p90_h": float(final_available.total_h.quantile(0.9)),
        "pending_eventual_p90_h": float(final_pending.total_h.quantile(0.9)),
    }
    print(json.dumps({"folds": folds, "p90": quantiles, "final_scope": final_scope,
                      "end_offset": offset},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
