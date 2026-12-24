"""Replay the selected M4 model on the F06 four-scenario design."""

import json

import numpy as np
import pandas as pd
from run_f10i_m4 import SELECTION, training

from delivery_sim.improvement import COLS, MODULUS, available, settings, sha256, states
from delivery_sim.regional_model import (
    META,
    TABLES,
    config,
    write_csv,
    write_json,
)
from delivery_sim.simulation import replication_kpis, run_replication

COMMON = TABLES / "F10I_M4_common_inputs.csv"
ORDERS = TABLES / "F10I_M4_python_orders.csv"
EVENTS = TABLES / "F10I_M4_python_events.csv"


def group_indices(pool, quarters, customer_states, draws, minimum=200):
    """Return source row positions and fallback levels for known query attributes."""
    hq = pool.purchase_timestamp.dt.quarter.to_numpy()
    hs = pool.customer_state.to_numpy()
    result = np.empty(len(draws), dtype=np.int64)
    levels = np.empty(len(draws), dtype=object)
    for q in np.unique(quarters):
        qm = quarters == q
        qp = np.flatnonzero(hq == q)
        for state in np.unique(customer_states[qm]):
            mask = qm & (customer_states == state)
            group = np.flatnonzero((hq == q) & (hs == state))
            if state != "UNKNOWN" and len(group) >= minimum:
                candidates, level = group, "quarter_state"
            elif len(qp) >= minimum:
                candidates, level = qp, "quarter"
            else:
                candidates, level = np.arange(len(pool)), "global"
            result[mask] = candidates[(len(candidates) * draws[mask] - 1) // MODULUS]
            levels[mask] = level
    return result, levels


def prepare_inputs():
    """Draw purchase-time states by quarter using the preregistered extra stream."""
    selected = json.loads(SELECTION.read_text("utf-8"))
    if selected["selected"] != "M4":
        raise ValueError("M4 was not selected")
    base = settings()
    pool = available(training(), pd.Timestamp(base["final_cutoff"]))
    frame = pd.read_csv(TABLES / "simulation_inputs.csv")
    if sha256(TABLES / "simulation_inputs.csv") != (
        "5bca0a7a66552264d274a20955766be8ce424d7fb8c396975829636aa6802641"
    ):
        raise ValueError("F06 inputs changed")
    dates = pd.Timestamp(base["final_cutoff"]) + pd.to_timedelta(
        np.rint(frame.arrival_h * 3600).astype("int64"), unit="s"
    )
    quarters = dates.dt.quarter.to_numpy()
    hq = pool.purchase_timestamp.dt.quarter.to_numpy()
    extra = states(len(frame), 3000000)
    query_states = np.empty(len(frame), dtype=object)
    for q in np.unique(quarters):
        mask = quarters == q
        candidates = np.flatnonzero(hq == q)
        if len(candidates) < config()["minimum_group_size"]:
            candidates = np.arange(len(pool))
        pos = candidates[(len(candidates) * extra[mask] - 1) // MODULUS]
        query_states[mask] = pool.customer_state.to_numpy()[pos]
    indices, levels = group_indices(
        pool, quarters, query_states, frame.state_pre.to_numpy(dtype=np.int64)
    )
    frame["calendar_purchase"] = dates.astype(str)
    frame["quarter"] = quarters
    frame["customer_state"] = query_states
    frame["state_location_lcg"] = extra
    frame["pool_position"] = indices + 1
    frame["fallback_level"] = levels
    frame[["pre_base_h", "transit_base_h", "promised_h"]] = pool.iloc[indices][
        list(COLS)
    ].to_numpy()
    return frame, pool


def main():
    """Run actual SimPy processes and retain order, event, and KPI evidence."""
    manifest = META / "F10I_M4_simulation.json"
    if any(p.exists() for p in (COMMON, ORDERS, EVENTS, manifest)):
        raise ValueError("Simulation evidence already exists")
    frame, _ = prepare_inputs()
    write_csv(COMMON.name, frame)
    factors = json.loads((META / "experiment_manifest.json").read_text("utf-8"))["scenario_factors"]
    kpis = []
    first = True
    for repeat, block in frame.groupby("repeat_id", sort=True):
        for scenario, factor in factors.items():
            orders, events, wip = run_replication(block, scenario, factor)
            for result, path in ((orders, ORDERS), (events, EVENTS)):
                result.to_csv(
                    path,
                    mode="w" if first else "a",
                    header=first,
                    index=False,
                    float_format="%.17g",
                    lineterminator="\n",
                )
            first = False
            kpis.append(replication_kpis(orders, wip))
        print(f"Completed repeat {repeat}", flush=True)
    write_csv("F10I_M4_python_kpis.csv", pd.DataFrame(kpis))
    paths = (COMMON, ORDERS, EVENTS, TABLES / "F10I_M4_python_kpis.csv")
    write_json(
        manifest,
        {
            "model": "M4",
            "runs": len(kpis),
            "orders": len(frame) * 4,
            "events": len(frame) * 12,
            "state_stream_offset": 3000000,
            "outputs": {p.name: sha256(p) for p in paths},
        },
    )


if __name__ == "__main__":
    main()
