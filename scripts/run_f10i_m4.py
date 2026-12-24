"""Run the preregistered F10I-M4 comparison, freeze, and single holdout evaluation."""

import argparse
import json

import numpy as np
import pandas as pd

from delivery_sim.improvement import COLS, available, compare, settings, sha256, states
from delivery_sim.regional_model import (
    CUSTOMERS,
    META,
    ORDERS,
    ROOT,
    TABLES,
    attach_states,
    config,
    customer_map,
    sample,
    source_hashes,
    write_csv,
    write_json,
)

SELECTION = META / "F10I_M4_selection.json"
DATA = META / "F10I_M4_data.json"
EXTERNAL = META / "F10I_M4_external.json"
INTERNAL_TABLES = ("F10I_M4_model_comparison.csv", "F10I_M4_fold_scores.csv",
                   "F10I_M4_fallback.csv")


def profile():
    """Audit source keys and join cardinality without inspecting delivery outcomes."""
    if DATA.exists():
        raise ValueError("Data profile already exists")
    raw = pd.read_csv(ORDERS, dtype=str, keep_default_na=False)
    customers = pd.read_csv(CUSTOMERS, dtype=str, keep_default_na=False)
    mapping = customer_map()
    joined = raw.merge(customers[["customer_id", "customer_state"]], on="customer_id",
                       how="left", validate="many_to_one", indicator=True)
    if not raw.order_id.is_unique or len(joined) != len(raw):
        raise ValueError("Order join is not one row per order")
    record = {
        "source": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        "download": "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce/olist_customers_dataset.csv?datasetVersionNumber=2",
        "version": 2, "license": "CC BY-NC-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "customer_sha256": sha256(CUSTOMERS), "order_sha256": sha256(ORDERS),
        "customer_rows": len(customers), "customer_columns": len(customers.columns),
        "order_rows": len(raw), "order_columns": len(raw.columns),
        "duplicate_customer_ids": int(customers.customer_id.duplicated().sum()),
        "duplicate_order_ids": int(raw.order_id.duplicated().sum()),
        "missing_customer_fields": {c: int(customers[c].eq("").sum()) for c in customers},
        "missing_order_keys": int(raw.customer_id.eq("").sum()),
        "unmatched_orders": int(joined._merge.ne("both").sum()),
        "joined_rows": len(joined), "state_counts": mapping.value_counts().sort_index().to_dict(),
        "assumption": ("Customer state is known at purchase; raw data does not establish "
                       "availability time."),
    }
    write_json(DATA, record)


def training():
    """Load only the training cohort with the purchase-time state feature."""
    frame = pd.read_csv(ROOT / "data/processed/orders_train.csv",
                        parse_dates=["purchase_timestamp", "delivery_timestamp"])
    if len(frame) != 76215 or not frame.split.eq("train").all():
        raise ValueError("Unexpected training cohort")
    return attach_states(frame, customer_map())


def internal():
    """Compare the three fixed candidates on identical chronological folds."""
    if SELECTION.exists() or any((TABLES / n).exists() for n in INTERNAL_TABLES):
        raise ValueError("Internal results already exist")
    cfg, base, train = config(), settings(), training()
    final = pd.Timestamp(base["final_cutoff"])
    offset = cfg["service_stream_offset"]
    rows, fallbacks = [], []
    for fold, (start, end) in enumerate(base["folds"]):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pool = available(train, start)
        validation = train.loc[(train.purchase_timestamp >= start) &
                               (train.purchase_timestamp < end) &
                               (train.delivery_timestamp < final)].reset_index(drop=True)
        if pool.empty or validation.empty:
            raise ValueError("Empty chronological fold")
        n = len(validation) * cfg["replications"]
        draws = states(n, offset)
        query = pd.concat([validation[["purchase_timestamp", "customer_state"]]] *
                          cfg["replications"], ignore_index=True)
        observed = validation[list(COLS)].to_numpy(dtype=float)
        for model in cfg["models"]:
            values, levels = sample(model, pool, query, draws, cfg["minimum_group_size"])
            for row in compare(values, np.tile(observed, (cfg["replications"], 1)), base):
                rows.append({"fold": fold, "model": model, **row})
            counts = pd.Series(levels).value_counts()
            for level in ("quarter_state", "quarter", "global"):
                fallbacks.append({"fold": fold, "model": model, "pool": level,
                                  "count": int(counts.get(level, 0)), "total": n,
                                  "fraction": int(counts.get(level, 0)) / n})
        offset += n
    detail = pd.DataFrame(rows)
    scores = detail.groupby(["model", "fold"], sort=True).score_term.mean().reset_index()
    ranking = []
    for model in cfg["models"]:
        x = scores.loc[scores.model.eq(model), "score_term"]
        ranking.append({"model": model, "mean_score": float(x.mean()), "fold_sd": float(x.std()),
                        "selection_score": float(x.mean() + cfg["stability_penalty"] * x.std())})
    rank = pd.DataFrame(ranking)
    best = rank.selection_score.min()
    eligible = set(rank.loc[rank.selection_score <= best * (1 + cfg["near_tie_fraction"]), "model"])
    selected = next(m for m in cfg["tie_order"] if m in eligible)
    write_csv(INTERNAL_TABLES[0], detail)
    write_csv(INTERNAL_TABLES[1], scores)
    write_csv(INTERNAL_TABLES[2], pd.DataFrame(fallbacks))
    write_json(SELECTION, {"version": cfg["version"], "selected": selected,
                           "ranking": ranking, "stream_end_offset": offset,
                           "source_hashes": source_hashes(), "data_profile_sha256": sha256(DATA),
                           "tables": {n: sha256(TABLES / n) for n in INTERNAL_TABLES},
                           "external_used": False})
    print(rank.to_string(index=False), "\nSelected:", selected, flush=True)


def external():
    """Evaluate only the frozen winner on the previously inspected holdout once."""
    if EXTERNAL.exists() or (TABLES / "F10I_M4_validation.csv").exists():
        raise ValueError("External evaluation already exists")
    frozen = json.loads(SELECTION.read_text(encoding="utf-8"))
    if frozen["source_hashes"] != source_hashes() or frozen["data_profile_sha256"] != sha256(DATA):
        raise ValueError("Frozen sources changed")
    if any(sha256(TABLES / n) != h for n, h in frozen["tables"].items()):
        raise ValueError("Frozen internal results changed")
    cfg, base = config(), settings()
    pool = available(training(), pd.Timestamp(base["final_cutoff"]))
    held = pd.read_csv(ROOT / "data/processed/orders_validation.csv",
                       parse_dates=["purchase_timestamp", "delivery_timestamp"])
    held = attach_states(held, customer_map())
    if len(held) != 19054 or not held.split.eq("validation").all() or not set(
            pool.order_id).isdisjoint(held.order_id):
        raise ValueError("Invalid external cohort")
    n = len(held) * cfg["replications"]
    draws = states(n, frozen["stream_end_offset"])
    query = pd.concat([held[["purchase_timestamp", "customer_state"]]] * cfg["replications"],
                      ignore_index=True)
    values, levels = sample(frozen["selected"], pool, query, draws, cfg["minimum_group_size"])
    observed = np.tile(held[list(COLS)].to_numpy(dtype=float), (cfg["replications"], 1))
    metrics = pd.DataFrame(compare(values, observed, base))
    metrics["model"] = frozen["selected"]
    write_csv("F10I_M4_validation.csv", metrics)
    write_json(EXTERNAL, {"selected": frozen["selected"], "blind": False, "retuned": False,
                          "held_orders": len(held), "pool_rows": len(pool), "draws": n,
                          "selection_sha256": sha256(SELECTION),
                          "held_sha256": sha256(ROOT / "data/processed/orders_validation.csv"),
                          "validation_sha256": sha256(TABLES / "F10I_M4_validation.csv"),
                          "fallback_counts": pd.Series(levels).value_counts().to_dict()})
    print(metrics[["metric", "simulated", "observed", "relative_error_pct"]].to_string(index=False))


def main():
    """Dispatch explicit stages to prevent accidental holdout reuse."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["profile", "internal", "external"])
    args = parser.parse_args()
    {"profile": profile, "internal": internal, "external": external}[args.stage]()


if __name__ == "__main__":
    main()
