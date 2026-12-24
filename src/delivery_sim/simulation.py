"""F07 finite-cohort SimPy replay of F06 orders and deterministic WIP accounting."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
import simpy

RESULT_COLUMNS = (
    "repeat_id", "scenario_id", "sim_id", "order_index", "u_arrival", "u_pre",
    "u_transit", "u_promised", "gap_h", "arrival_h", "pre_base_h",
    "transit_base_h", "pre_h", "transit_h", "promised_h", "handoff_h",
    "delivery_h", "total_h", "due_h", "late_h", "on_time",
)
EVENT_COLUMNS = (
    "scenario_id", "repeat_id", "event_sequence", "time_h", "event_type",
    "sim_id", "order_index", "wip_before", "wip_after", "pre_stage_wip",
    "transit_stage_wip",
)
TICKS_PER_HOUR = 18_000  # fifths of a second, exact for factor 4/5
PHASE = {"arrival": 0, "handoff": 1, "delivery": 2}


def _seconds(value: float) -> int:
    """Check that an F02/F06 hour duration came from whole source seconds."""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Simulation durations must be finite and nonnegative.")
    second = round(number * 3600)
    if abs(number * 3600 - second) > 1e-7:
        raise ValueError("Simulation duration does not preserve source-second precision.")
    return second


def _ticks(value: float) -> int:
    """Map an actual SimPy event hour to a fifth-second comparison grid."""
    tick = round(value * TICKS_PER_HOUR)
    if abs(value * TICKS_PER_HOUR - tick) > 1e-6:
        raise ArithmeticError("SimPy event time diverges from canonical fifth-second time.")
    return tick


def _validate_orders(orders: pd.DataFrame, factors: dict) -> None:
    """Reject incomplete, duplicate, unsorted, or invalid replay inputs."""
    required = {
        "repeat_id", "order_index", "sim_id", "u_arrival", "u_pre", "u_transit",
        "u_promised", "gap_h", "arrival_h", "pre_base_h", "transit_base_h",
        "promised_h",
    }
    if not isinstance(orders, pd.DataFrame) or not required.issubset(orders.columns):
        raise ValueError("F07 replay input is missing required F06 columns.")
    if orders.empty or orders["sim_id"].isna().any() or not orders["sim_id"].is_unique:
        raise ValueError("F07 replay requires nonempty unique sim_id values.")
    if orders["repeat_id"].nunique() != 1:
        raise ValueError("A run must contain exactly one repeat_id.")
    if orders["order_index"].tolist() != list(range(1, len(orders) + 1)):
        raise ValueError("F07 order_index must be contiguous from one.")
    if set(factors) != {"pre_factor", "transit_factor"}:
        raise ValueError("Scenario must supply both delay factors.")
    if not all(math.isfinite(float(v)) and 0 < float(v) <= 1 for v in factors.values()):
        raise ValueError("Scenario factors must be finite in (0, 1].")
    if any(float(v) not in {0.8, 1.0} for v in factors.values()):
        raise ValueError("F07 supports only manifest factors 0.8 and 1.0.")
    for name in ("gap_h", "arrival_h", "pre_base_h", "transit_base_h", "promised_h"):
        for value in orders[name]:
            _seconds(value)
    for name in ("u_arrival", "u_pre", "u_transit", "u_promised"):
        values = orders[name].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)) or np.any((values <= 0) | (values >= 1)):
            raise ValueError(f"Invalid uniform column {name}.")
    arrival = orders["arrival_h"].to_numpy(dtype=float)
    if arrival[0] != 0 or np.any(np.diff(arrival) < -1e-10):
        raise ValueError("Replay arrivals must begin at zero and be nondecreasing.")


def _canonical_log(
    raw_events: list[tuple[int, float, str, int, str]],
    scenario_id: str,
    repeat_id: int,
) -> tuple[pd.DataFrame, dict]:
    """Order real event timestamps by tick, order index and causal phase."""
    ordered = sorted(raw_events, key=lambda e: (e[0], e[3], PHASE[e[2]]))
    wip = pre = transit = 0
    area = pre_area = transit_area = 0.0
    max_wip = 0
    previous_tick = 0
    previous_group = None
    rows = []
    for sequence, (tick, time_h, kind, order_index, sim_id) in enumerate(ordered, 1):
        if tick != previous_tick:
            dt = (tick - previous_tick) / TICKS_PER_HOUR
            area += wip * dt
            pre_area += pre * dt
            transit_area += transit * dt
            previous_tick = tick
        if previous_group is not None and tick != previous_group:
            # At a shared timestamp, half-open active intervals use the net state.
            max_wip = max(max_wip, rows[-1][8])
        before = wip
        if kind == "arrival":
            wip += 1
            pre += 1
        elif kind == "handoff":
            pre -= 1
            transit += 1
        else:
            transit -= 1
            wip -= 1
        if min(wip, pre, transit) < 0 or wip != pre + transit:
            raise ArithmeticError("Negative or inconsistent stage WIP.")
        rows.append((
            scenario_id, repeat_id, sequence, time_h, kind, sim_id,
            order_index, before, wip, pre, transit,
        ))
        previous_group = tick
    if rows:
        max_wip = max(max_wip, rows[-1][8])
    if wip or pre or transit:
        raise ArithmeticError("Outstanding orders remain after drain.")
    return pd.DataFrame.from_records(rows, columns=EVENT_COLUMNS), {
        "wip_area_order_hours": area,
        "pre_wip_area_order_hours": pre_area,
        "transit_wip_area_order_hours": transit_area,
        "max_wip": max_wip,
        "final_wip": wip,
        "final_pre_wip": pre,
        "final_transit_wip": transit,
    }


def run_replication(
    orders: pd.DataFrame, scenario_id: str, factors: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run one isolated SimPy environment to its last real delivery event."""
    _validate_orders(orders, factors)
    if not isinstance(scenario_id, str) or not scenario_id:
        raise ValueError("Scenario ID must be nonempty.")
    repeat_id = int(orders.iloc[0]["repeat_id"])
    env = simpy.Environment()
    raw_events: list[tuple[int, float, str, int, str]] = []
    records: list[dict] = []
    callback_counts: Counter[str] = Counter()

    def record(kind: str, order_index: int, sim_id: str) -> float:
        """Capture an event only when its SimPy process executes."""
        actual = float(env.now)
        raw_events.append((_ticks(actual), actual, kind, order_index, sim_id))
        callback_counts[kind] += 1
        return actual

    def order_process(row: object):
        """Execute Source, unlimited pre delay, unlimited transit delay, Sink."""
        index = int(row.order_index)
        sim_id = str(row.sim_id)
        yield env.timeout(float(row.arrival_h))
        arrival = record("arrival", index, sim_id)
        pre_h = float(row.pre_base_h) * float(factors["pre_factor"])
        transit_h = float(row.transit_base_h) * float(factors["transit_factor"])
        yield env.timeout(pre_h)
        handoff = record("handoff", index, sim_id)
        yield env.timeout(transit_h)
        delivery = record("delivery", index, sim_id)
        # Source-second durations and 4/5 factors give exact fifth-second SLA.
        pre_ticks = _seconds(row.pre_base_h) * round(5 * factors["pre_factor"])
        transit_ticks = _seconds(row.transit_base_h) * round(5 * factors["transit_factor"])
        promised_ticks = _seconds(row.promised_h) * 5
        difference_ticks = pre_ticks + transit_ticks - promised_ticks
        due_h = arrival + float(row.promised_h)
        records.append({
            "repeat_id": repeat_id, "scenario_id": scenario_id, "sim_id": sim_id,
            "order_index": index, "u_arrival": row.u_arrival, "u_pre": row.u_pre,
            "u_transit": row.u_transit, "u_promised": row.u_promised,
            "gap_h": row.gap_h, "arrival_h": arrival,
            "pre_base_h": row.pre_base_h, "transit_base_h": row.transit_base_h,
            "pre_h": pre_h, "transit_h": transit_h, "promised_h": row.promised_h,
            "handoff_h": handoff, "delivery_h": delivery,
            "total_h": delivery - arrival, "due_h": due_h,
            "late_h": max(0, difference_ticks) / TICKS_PER_HOUR,
            "on_time": int(difference_ticks < 0),
        })

    for order in orders.itertuples(index=False):
        env.process(order_process(order))
    env.run()  # no fixed stop time; all created processes drain
    n = len(orders)
    if any(callback_counts[k] != n for k in PHASE):
        raise ArithmeticError(f"Missing SimPy callbacks: {dict(callback_counts)}.")
    results = pd.DataFrame.from_records(records, columns=RESULT_COLUMNS).sort_values(
        "order_index", kind="stable"
    ).reset_index(drop=True)
    events, wip = _canonical_log(raw_events, scenario_id, repeat_id)
    if len(events) != 3 * n:
        raise ArithmeticError("Expected exactly three real events per order.")
    end_time = float(results["delivery_h"].max())
    if abs(float(env.now) - end_time) > 1e-9:
        raise ArithmeticError("SimPy stopped before the last delivery.")
    if not math.isclose(
        wip["wip_area_order_hours"], float(results["total_h"].sum()),
        abs_tol=1e-6, rel_tol=1e-9,
    ):
        raise ArithmeticError("WIP event area differs from sum of sojourn times.")
    if not math.isclose(
        wip["pre_wip_area_order_hours"], float(results["pre_h"].sum()),
        abs_tol=1e-6, rel_tol=1e-9,
    ) or not math.isclose(
        wip["transit_wip_area_order_hours"], float(results["transit_h"].sum()),
        abs_tol=1e-6, rel_tol=1e-9,
    ):
        raise ArithmeticError("Stage WIP area differs from source delays.")
    wip.update({
        "orders_arrived": callback_counts["arrival"],
        "orders_handed_off": callback_counts["handoff"],
        "orders_delivered": callback_counts["delivery"],
        "outstanding_orders": n - callback_counts["delivery"],
        "end_time_h": end_time,
    })
    return results, events, wip


def replication_kpis(results: pd.DataFrame, wip: dict) -> dict:
    """Summarize one complete finite cohort without confidence intervals."""
    n = len(results)
    late = results.loc[results["on_time"] == 0, "late_h"]
    total = results["total_h"].to_numpy(dtype=float)
    end = wip["end_time_h"]
    return {
        "scenario_id": results.iloc[0]["scenario_id"],
        "repeat_id": int(results.iloc[0]["repeat_id"]),
        "orders_expected": n,
        "orders_arrived": wip["orders_arrived"],
        "orders_handed_off": wip["orders_handed_off"],
        "orders_delivered": wip["orders_delivered"],
        "outstanding_orders": wip["outstanding_orders"],
        "mean_pre_h": float(results["pre_h"].mean()),
        "mean_transit_h": float(results["transit_h"].mean()),
        "mean_total_h": float(np.mean(total)),
        "median_total_h": float(np.percentile(total, 50, method="linear")),
        "p90_total_h": float(np.percentile(total, 90, method="linear")),
        "p95_total_h": float(np.percentile(total, 95, method="linear")),
        "p99_total_h": float(np.percentile(total, 99, method="linear")),
        "maximum_total_h": float(np.max(total)),
        "mean_promised_h": float(results["promised_h"].mean()),
        "mean_late_h": float(results["late_h"].mean()),
        "mean_late_among_late_orders_h": float(late.mean()) if len(late) else None,
        "on_time_count": int(results["on_time"].sum()),
        "late_order_count": int((results["on_time"] == 0).sum()),
        "positive_lateness_count": int((results["late_h"] > 0).sum()),
        "on_time_rate": float(results["on_time"].mean()),
        "late_order_rate": float((results["on_time"] == 0).mean()),
        "end_time_h": end,
        "wip_area_order_hours": wip["wip_area_order_hours"],
        "mean_wip": wip["wip_area_order_hours"] / end if end > 0 else None,
        "max_wip": wip["max_wip"],
        "final_wip": wip["final_wip"],
        "throughput_orders_per_hour": n / end if end > 0 else None,
    }
