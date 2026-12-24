"""Independently reconstruct M4 selection, external metrics and SimPy results."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
META = ROOT / "data/metadata"
COLS = ["pre_carrier_h", "transit_h", "promised_h"]
METRICS = [
    "mean_total_h",
    "median_total_h",
    "p90_total_h",
    "p95_total_h",
    "mean_pre_h",
    "mean_transit_h",
    "mean_late_h",
    "on_time_rate",
    "ecdf_d",
]
M = 2147483647


def check(condition, message):
    """Fail on any discrepancy in the independent reconstruction."""
    if not condition:
        raise AssertionError(message)


def stream(n, offset):
    """Generate the Park–Miller stream independently using integer arithmetic."""
    x = pow(16807, offset, M)
    values = np.empty(n, dtype=np.int64)
    for i in range(n):
        x = 16807 * x % M
        values[i] = x
    return values


def independent_sample(model, pool, query, draws):
    """Resolve group membership using ordered lists of historical row positions."""
    groups = {"all": list(range(len(pool)))}
    for i, (date, state) in enumerate(
        zip(pool.purchase_timestamp, pool.customer_state, strict=True)
    ):
        q = date.quarter
        groups.setdefault(q, []).append(i)
        groups.setdefault((q, state), []).append(i)
    indices = np.empty(len(query), dtype=np.int64)
    cache = {}
    for i, (q, state, draw) in enumerate(
        zip(query.purchase_timestamp.dt.quarter, query.customer_state, draws, strict=True)
    ):
        key = (q, state)
        if key not in cache:
            if model == "M0":
                group = groups["all"]
            elif model == "M1":
                group = groups.get(q, [])
                if len(group) < 200:
                    group = groups["all"]
            else:
                group = groups.get(key, []) if state != "UNKNOWN" else []
                if len(group) < 200:
                    group = groups.get(q, [])
                if len(group) < 200:
                    group = groups["all"]
            cache[key] = group
        group = cache[key]
        indices[i] = group[(len(group) * int(draw) - 1) // M]
    return pool.iloc[indices][COLS].to_numpy(dtype=float)


def independent_metrics(sample, observed):
    """Compute metrics from source-second totals and SciPy's two-sample KS statistic."""

    def statistics(a):
        sec = np.rint(a * 3600).astype(np.int64)
        total = sec[:, 0] + sec[:, 1]
        late = total - sec[:, 2]
        return [
            total.mean() / 3600,
            np.quantile(total, 0.5) / 3600,
            np.quantile(total, 0.9) / 3600,
            np.quantile(total, 0.95) / 3600,
            sec[:, 0].mean() / 3600,
            sec[:, 1].mean() / 3600,
            np.maximum(late, 0).mean() / 3600,
            (late < 0).mean(),
        ], total

    sim, a = statistics(sample)
    obs, b = statistics(observed)
    return np.array([*sim, ks_2samp(a, b, method="asymp").statistic]), np.array([*obs, 0.0])


def verify_rows(rows, sample, observed):
    """Check every stored metric and normalized score."""
    sim, obs = independent_metrics(sample, observed)
    for j, metric in enumerate(METRICS):
        row = rows.loc[metric]
        diff = abs(sim[j] - obs[j])
        if metric == "ecdf_d":
            score = diff / 0.1
        elif metric == "on_time_rate":
            score = diff * 100 / 5
        else:
            score = diff / max(abs(obs[j]), 1) * 100 / 15
        check(
            np.allclose(
                [row.simulated, row.observed, row.absolute_difference, row.score_term],
                [sim[j], obs[j], diff, score],
                atol=1e-8,
                rtol=1e-9,
            ),
            metric,
        )


def main():
    """Rebuild the experiment from raw join keys and verify frozen results."""
    train = pd.read_csv(
        ROOT / "data/processed/orders_train.csv",
        parse_dates=["purchase_timestamp", "delivery_timestamp"],
    )
    orders = pd.read_csv(
        ROOT / "data/raw/olist_orders_dataset.csv", usecols=["order_id", "customer_id"]
    )
    customers = pd.read_csv(
        ROOT / "data/raw/olist_customers_dataset.csv", usecols=["customer_id", "customer_state"]
    )
    mapping = orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
    check(mapping.order_id.is_unique and len(mapping) == len(orders), "Join cardinality")
    mapping = mapping.set_index("order_id").customer_state
    train["customer_state"] = train.order_id.map(mapping).fillna("UNKNOWN")
    cfg = json.loads((ROOT / "config/f10_improvement_v1.json").read_text("utf-8"))
    results = pd.read_csv(TABLES / "F10I_M4_model_comparison.csv").set_index(
        ["fold", "model", "metric"]
    )
    fallback = pd.read_csv(TABLES / "F10I_M4_fallback.csv").set_index(["fold", "model", "pool"])
    offset = 120000
    for fold, (start, end) in enumerate(cfg["folds"]):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pool = train.loc[(train.purchase_timestamp < start) & (train.delivery_timestamp < start)]
        valid = train.loc[
            (train.purchase_timestamp >= start)
            & (train.purchase_timestamp < end)
            & (train.delivery_timestamp < pd.Timestamp(cfg["final_cutoff"]))
        ]
        query = pd.concat([valid] * 30, ignore_index=True)
        draws = stream(len(query), offset)
        for model in ("M0", "M1", "M4"):
            sample = independent_sample(model, pool, query, draws)
            verify_rows(results.loc[(fold, model)], sample, query[COLS].to_numpy(dtype=float))
        quarter_counts = pool.groupby(pool.purchase_timestamp.dt.quarter).size().to_dict()
        state_counts = pool.groupby([pool.purchase_timestamp.dt.quarter, "customer_state"]).size()
        levels = []
        for q, state in zip(valid.purchase_timestamp.dt.quarter, valid.customer_state, strict=True):
            if state != "UNKNOWN" and state_counts.get((q, state), 0) >= 200:
                levels.append("quarter_state")
            elif quarter_counts.get(q, 0) >= 200:
                levels.append("quarter")
            else:
                levels.append("global")
        for level in ("quarter_state", "quarter", "global"):
            check(
                fallback.loc[(fold, "M4", level), "count"] == levels.count(level) * 30,
                "Fallback count",
            )
        offset += len(query)
    frozen = json.loads((META / "F10I_M4_selection.json").read_text("utf-8"))
    check(offset == frozen["stream_end_offset"], "Stream end")
    for name, expected in frozen["source_hashes"].items():
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
    scores = results.score_term.groupby(["model", "fold"]).mean().groupby("model")
    for entry in frozen["ranking"]:
        fold_scores = scores.get_group(entry["model"])
        expected = fold_scores.mean() + 0.25 * fold_scores.std(ddof=1)
        check(np.isclose(expected, entry["selection_score"]), "Selection score")
    best = min(entry["selection_score"] for entry in frozen["ranking"])
    eligible = {e["model"] for e in frozen["ranking"] if e["selection_score"] <= best * 1.02}
    check(
        frozen["selected"] == next(m for m in ["M0", "M1", "M4"] if m in eligible), "Selection rule"
    )
    held = pd.read_csv(
        ROOT / "data/processed/orders_validation.csv",
        parse_dates=["purchase_timestamp", "delivery_timestamp"],
    )
    held["customer_state"] = held.order_id.map(mapping).fillna("UNKNOWN")
    pool = train.loc[
        (train.purchase_timestamp < pd.Timestamp(cfg["final_cutoff"]))
        & (train.delivery_timestamp < pd.Timestamp(cfg["final_cutoff"]))
    ]
    verify_inputs(pool.reset_index(drop=True))
    query = pd.concat([held] * 30, ignore_index=True)
    sample = independent_sample(frozen["selected"], pool, query, stream(len(query), offset))
    rows = pd.read_csv(TABLES / "F10I_M4_validation.csv").set_index("metric")
    verify_rows(rows, sample, query[COLS].to_numpy(dtype=float))
    verify_python()
    print("PASS independent folds, external metric reconstruction and 120 SimPy runs")


def verify_inputs(pool):
    """Reconstruct the generated customer states and joint triples from F06 streams."""
    common = pd.read_csv(TABLES / "F10I_M4_common_inputs.csv")
    f06 = pd.read_csv(TABLES / "simulation_inputs.csv")
    for field in [
        "sim_id",
        "repeat_id",
        "order_index",
        "state_arrival",
        "state_pre",
        "state_transit",
        "state_promised",
        "arrival_h",
        "gap_h",
    ]:
        check(
            np.allclose(common[field], f06[field])
            if field not in ("sim_id",)
            else common[field].equals(f06[field]),
            f"F06 {field}",
        )
    dates = pd.Timestamp("2018-05-27 19:47:43") + pd.to_timedelta(
        np.rint(common.arrival_h * 3600).astype("int64"), unit="s"
    )
    quarter = dates.dt.quarter.to_numpy()
    check(np.array_equal(quarter, common.quarter), "Calendar quarter")
    extra = stream(len(common), 3000000)
    check(np.array_equal(extra, common.state_location_lcg), "State stream")
    history_q = pool.purchase_timestamp.dt.quarter.to_numpy()
    history_s = pool.customer_state.to_numpy()
    expected = np.empty(len(common), dtype=object)
    for q in np.unique(quarter):
        positions = np.flatnonzero(history_q == q)
        if len(positions) < 200:
            positions = np.arange(len(pool))
        mask = quarter == q
        ranks = (len(positions) * extra[mask] - 1) // M
        expected[mask] = history_s[positions[ranks]]
    check(np.array_equal(expected, common.customer_state), "Generated state")
    query = pd.DataFrame({"purchase_timestamp": dates, "customer_state": expected})
    triples = independent_sample(
        "M4", pool.reset_index(drop=True), query, common.state_pre.to_numpy(dtype=np.int64)
    )
    check(
        np.allclose(
            triples, common[["pre_base_h", "transit_base_h", "promised_h"]], rtol=1e-12, atol=1e-9
        ),
        "Generated joint triples",
    )


def verify_python():
    """Check every simulated order, SLA decision, event and KPI from integer ticks."""
    inputs = pd.read_csv(TABLES / "F10I_M4_common_inputs.csv")
    orders = pd.read_csv(TABLES / "F10I_M4_python_orders.csv")
    events = pd.read_csv(TABLES / "F10I_M4_python_events.csv")
    kpis = pd.read_csv(TABLES / "F10I_M4_python_kpis.csv").set_index(["scenario_id", "repeat_id"])
    check(len(inputs) == 30000 and len(orders) == 120000 and len(events) == 360000, "Coverage")
    factors = {"S0": (5, 5), "S1": (4, 5), "S2": (5, 4), "S3": (4, 4)}
    for (scenario, repeat), block in orders.groupby(["scenario_id", "repeat_id"]):
        block = block.sort_values("order_index")
        src = inputs.loc[inputs.repeat_id.eq(repeat)].sort_values("order_index")
        check(block.sim_id.tolist() == src.sim_id.tolist(), "Order identities")
        pre = np.rint(src.pre_base_h * 3600).astype(np.int64).to_numpy() * factors[scenario][0]
        transit = (
            np.rint(src.transit_base_h * 3600).astype(np.int64).to_numpy() * factors[scenario][1]
        )
        promise = np.rint(src.promised_h * 1800 * 10).astype(np.int64).to_numpy()
        arrival = np.rint(src.arrival_h * 18000).astype(np.int64).to_numpy()
        for col, expected in [
            ("handoff_h", arrival + pre),
            ("delivery_h", arrival + pre + transit),
            ("total_h", pre + transit),
            ("late_h", np.maximum(pre + transit - promise, 0)),
        ]:
            check(np.array_equal(np.rint(block[col] * 18000).astype(np.int64), expected), col)
        check(np.array_equal(block.on_time, pre + transit < promise), "SLA")
        ev = events.loc[(events.scenario_id == scenario) & (events.repeat_id == repeat)]
        check(len(ev) == 3000, "Events")
        row = kpis.loc[(scenario, repeat)]
        check(
            np.allclose(
                [row.mean_total_h, row.mean_late_h, row.on_time_rate],
                [
                    (pre + transit).mean() / 18000,
                    np.maximum(pre + transit - promise, 0).mean() / 18000,
                    (pre + transit < promise).mean(),
                ],
                rtol=1e-9,
                atol=1e-6,
            ),
            "KPI",
        )


if __name__ == "__main__":
    main()
