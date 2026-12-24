"""F07 verified full-factorial SimPy execution and deterministic output files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import simpy

from delivery_sim.experiment_inputs import (
    _manifest_entry,
    verify_output_manifest,
    verify_prerequisites,
)
from delivery_sim.simulation import replication_kpis, run_replication
from delivery_sim.statistical_analysis import sha256, write_csv, write_json

F06_INPUT_HASH = "5bca0a7a66552264d274a20955766be8ce424d7fb8c396975829636aa6802641"
F06_EXPERIMENT_HASH = "2c66a1f7ac561fe0ea98fcb0174a5ea865e0181b634f42a6f568bbcc905786c6"
F06_SUMMARY_HASH = "c8a31ffe69b385398bb551d543011262357a956b3a1d008e91c46413a7c15abc"
F06_MANIFEST_HASH = "930c684ae423d67726cc6e78374fe2c99c182dd250717eefebd037353b84034d"


def load_inputs(root: Path) -> tuple[pd.DataFrame, dict, dict]:
    """Verify prior stage bytes and read only the F06 common replay inputs."""
    prior = verify_prerequisites(root)
    known = {
        "outputs/tables/simulation_inputs.csv": F06_INPUT_HASH,
        "data/metadata/experiment_manifest.json": F06_EXPERIMENT_HASH,
        "data/metadata/F06_variate_summary.json": F06_SUMMARY_HASH,
        "data/metadata/F06_output_manifest.json": F06_MANIFEST_HASH,
    }
    for relative, expected in known.items():
        if sha256(root / relative) != expected:
            raise ValueError(f"F07 prerequisite hash mismatch: {relative}.")
    manifest = json.loads((root / "data/metadata/F06_output_manifest.json").read_text(
        encoding="utf-8"
    ))
    verify_output_manifest(root, manifest)
    experiment = json.loads((root / "data/metadata/experiment_manifest.json").read_text(
        encoding="utf-8"
    ))
    input_path = root / experiment["simulation_inputs_path"]
    if input_path.stat().st_size != 9_144_147 or sha256(input_path) != experiment[
        "simulation_inputs_sha256"
    ]:
        raise ValueError("F06 common input byte size/hash differs from experiment manifest.")
    frame = pd.read_csv(input_path, encoding="utf-8", float_precision="round_trip")
    if len(frame) != 30_000 or list(frame.columns) != experiment[
        "simulation_inputs_schema"
    ] or len(frame.columns) != 25:
        raise ValueError("F06 common input row count/schema mismatch.")
    if frame.duplicated(["repeat_id", "sim_id"]).any():
        raise ValueError("F06 common input key is duplicated.")
    counts = frame.groupby("repeat_id").size()
    if counts.to_dict() != {r: 1000 for r in range(30)}:
        raise ValueError("F06 common input has incomplete repeat blocks.")
    if experiment["scenario_factors"] != {
        "S0": {"pre_factor": 1.0, "transit_factor": 1.0},
        "S1": {"pre_factor": 0.8, "transit_factor": 1.0},
        "S2": {"pre_factor": 1.0, "transit_factor": 0.8},
        "S3": {"pre_factor": 0.8, "transit_factor": 0.8},
    }:
        raise ValueError("F06 scenario factors differ from F07 contract.")
    return frame, experiment, prior


def _scenario_invariants(results: pd.DataFrame) -> dict[str, int]:
    """Compare each order across CRN scenarios without presuming S1/S2 order."""
    key = ["repeat_id", "sim_id"]
    base = results.loc[results["scenario_id"] == "S0"].set_index(key).sort_index()
    checks: dict[str, int] = {}
    shared = [
        "order_index", "u_arrival", "u_pre", "u_transit", "u_promised", "gap_h",
        "arrival_h", "pre_base_h", "transit_base_h", "promised_h",
    ]
    for scenario in ("S1", "S2", "S3"):
        other = results.loc[results["scenario_id"] == scenario].set_index(key).sort_index()
        if not base.index.equals(other.index):
            raise ArithmeticError(f"{scenario} CRN order keys differ from S0.")
        checks[f"{scenario}_shared_input_mismatch"] = int(np.count_nonzero(
            np.any(base[shared].to_numpy() != other[shared].to_numpy(), axis=1)
        ))
        checks[f"{scenario}_total_increase"] = int(np.count_nonzero(
            other["total_h"].to_numpy() - base["total_h"].to_numpy() > 1e-6
        ))
        checks[f"{scenario}_lateness_increase"] = int(np.count_nonzero(
            other["late_h"].to_numpy() - base["late_h"].to_numpy() > 1e-6
        ))
        checks[f"{scenario}_on_time_reversal"] = int(np.count_nonzero(
            (base["on_time"].to_numpy() == 1) & (other["on_time"].to_numpy() == 0)
        ))
    third = results.loc[results["scenario_id"] == "S3"].set_index(key).sort_index()
    for scenario in ("S1", "S2"):
        other = results.loc[results["scenario_id"] == scenario].set_index(key).sort_index()
        checks[f"S3_greater_than_{scenario}"] = int(np.count_nonzero(
            third["total_h"].to_numpy() - other["total_h"].to_numpy() > 1e-6
        ))
    checks["S3_twenty_percent_mismatch"] = int(np.count_nonzero(
        np.abs(third["total_h"].to_numpy() - 0.8 * base["total_h"].to_numpy()) > 1e-6
    ))
    checks["result_key_duplicates"] = int(results.duplicated(
        ["scenario_id", "repeat_id", "sim_id"]
    ).sum())
    if any(checks.values()):
        raise ArithmeticError(f"F07 cross-scenario invariant failures: {checks}.")
    return checks


def _scenario_summary(results: pd.DataFrame, kpis: pd.DataFrame) -> pd.DataFrame:
    """Compute pooled order means and counts, separate from repetition statistics."""
    rows = []
    for scenario, frame in results.groupby("scenario_id", sort=True):
        base = kpis.loc[kpis["scenario_id"] == scenario]
        rows.append({
            "scenario_id": scenario,
            "interpretation": "preliminary_f07_engine_performance_not_f10_inference",
            "run_count": len(base),
            "order_count": len(frame),
            "completed_count": int(base["orders_delivered"].sum()),
            "mean_total_h_pooled_orders": float(frame["total_h"].mean()),
            "mean_late_h_pooled_orders": float(frame["late_h"].mean()),
            "on_time_count": int(frame["on_time"].sum()),
            "late_order_count": int((frame["on_time"] == 0).sum()),
            "on_time_rate_pooled_orders": float(frame["on_time"].mean()),
            "mean_of_replication_p95_h": float(base["p95_total_h"].mean()),
        })
    summary = pd.DataFrame.from_records(rows)
    baseline = summary.iloc[0]
    summary["difference_mean_total_h_vs_S0"] = (
        summary["mean_total_h_pooled_orders"] - baseline["mean_total_h_pooled_orders"]
    )
    summary["difference_mean_late_h_vs_S0"] = (
        summary["mean_late_h_pooled_orders"] - baseline["mean_late_h_pooled_orders"]
    )
    summary["difference_on_time_rate_vs_S0"] = (
        summary["on_time_rate_pooled_orders"] - baseline["on_time_rate_pooled_orders"]
    )
    return summary


def run(root: Path) -> dict:
    """Execute all 120 isolated SimPy environments and write verifiable evidence."""
    from delivery_sim.simulation_plots import create_plots

    inputs, experiment, prior = load_inputs(root)
    fixture = pd.read_csv(root / "tests/fixtures/F07_synthetic_three_orders.csv")
    fixture_results, _, fixture_wip = run_replication(
        fixture, "S0", experiment["scenario_factors"]["S0"]
    )
    fixture_kpis = replication_kpis(fixture_results, fixture_wip)
    if fixture_results["on_time"].tolist() != [1, 0, 0] or not np.allclose(
        fixture_results["delivery_h"].to_numpy(), [5, 7, 5]
    ) or fixture_kpis["max_wip"] != 3 or fixture_kpis["wip_area_order_hours"] != 13:
        raise ArithmeticError("F07 synthetic specification fixture failed.")
    all_results = []
    all_events = []
    all_kpis = []
    for scenario, factors in sorted(experiment["scenario_factors"].items()):
        for repeat_id in range(experiment["repeat_count"]):
            block = inputs.loc[inputs["repeat_id"] == repeat_id]
            result, events, wip = run_replication(block, scenario, factors)
            all_results.append(result)
            all_events.append(events)
            all_kpis.append(replication_kpis(result, wip))
    results = pd.concat(all_results, ignore_index=True)
    events = pd.concat(all_events, ignore_index=True)
    kpis = pd.DataFrame.from_records(all_kpis)
    summary_table = _scenario_summary(results, kpis)
    if (len(results), len(events), len(kpis), len(summary_table)) != (
        120_000, 360_000, 120, 4
    ):
        raise ArithmeticError("F07 run/output counts differ from the contract.")
    checks = _scenario_invariants(results)
    paths = [
        write_csv(root, "simulation_results.csv", results),
        write_csv(root, "F07_event_log.csv", events),
        write_csv(root, "F07_replication_kpis.csv", kpis),
        write_csv(root, "F07_scenario_summary.csv", summary_table),
        write_csv(root, "F07_reference_inputs.csv", inputs.loc[
            inputs["repeat_id"] == 0
        ]),
        write_csv(root, "F07_reference_results.csv", results.loc[
            results["repeat_id"] == 0
        ]),
        write_csv(root, "F07_reference_kpis.csv", kpis.loc[kpis["repeat_id"] == 0]),
    ]
    paths.extend(create_plots(root, results, events, kpis, summary_table))
    reference_manifest = {
        "schema_version": "F07-reference-v1",
        "repeat_id": 0,
        "f06_input_sha256": F06_INPUT_HASH,
        "files": [_manifest_entry(root, path) for path in paths[4:7]],
        "role": "F08 Excel and F09 AnyLogic reference; AnyLogic reads inputs only",
    }
    reference_path = root / "data/metadata/F07_reference_manifest.json"
    write_json(reference_path, reference_manifest)
    paths.append(reference_path)
    verification_path = root / "data/metadata/F07_verification.json"
    # The separate checker imports no delivery_sim module and computes its own
    # all-row arithmetic, KPI, and half-open WIP sweep.
    result = subprocess.run(
        [sys.executable, str(root / "scripts/verify_f07_independent.py")],
        cwd=root, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ArithmeticError(f"Independent F07 verification failed: {result.stderr}")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    paths.append(verification_path)
    prior_after = load_inputs(root)[2]
    if prior_after != prior:
        raise ArithmeticError("F06 or earlier prerequisite changed during F07.")
    aggregate = summary_table.to_dict(orient="records")
    run_summary = {
        "schema_version": "F07-v1",
        "technical_spec_sha256": prior["sha256"]["docs/TECHNICAL_SPEC.md"],
        "f06_input_sha256": F06_INPUT_HASH,
        "f06_experiment_manifest_sha256": F06_EXPERIMENT_HASH,
        "f06_summary_sha256": F06_SUMMARY_HASH,
        "f06_output_manifest_sha256": F06_MANIFEST_HASH,
        "event_engine": "SimPy",
        "event_engine_version": simpy.__version__,
        "scenario_count": 4,
        "repetitions_per_scenario": 30,
        "orders_per_run": 1000,
        "run_count": 120,
        "result_row_count": len(results),
        "event_row_count": len(events),
        "completed_orders": int(kpis["orders_delivered"].sum()),
        "outstanding_orders": int(kpis["outstanding_orders"].sum()),
        "fixture": {
            "source": "tests/fixtures/F07_synthetic_three_orders.csv",
            "delivery_h": fixture_results["delivery_h"].tolist(),
            "on_time": fixture_results["on_time"].tolist(),
            "kpis": fixture_kpis,
        },
        "reference_repeat_kpis": kpis.loc[kpis["repeat_id"] == 0].to_dict(
            orient="records"
        ),
        "scenario_summary": aggregate,
        "scenario_invariant_violation_counts": checks,
        "independent_verification": verification,
        "limitations": [
            "Finite initially empty cohort; no stationary capacity inference",
            "Pre and transit are elapsed delays, not measured physical service",
            "No held-out validation or confidence intervals in F07",
            "AnyLogic and Excel execution belong to F08 and F09",
        ],
    }
    summary_path = root / "data/metadata/F07_simulation_summary.json"
    write_json(summary_path, run_summary)
    paths.append(summary_path)
    output_manifest = {
        "schema_version": "F07-v1",
        "files": [_manifest_entry(root, path) for path in paths],
    }
    manifest_path = root / "data/metadata/F07_simulation_manifest.json"
    write_json(manifest_path, output_manifest)
    verify_output_manifest(root, json.loads(manifest_path.read_text(encoding="utf-8")))
    return run_summary


def main() -> int:
    """CLI entry point with a clear nonzero failure."""
    root = Path(__file__).resolve().parents[2]
    try:
        result = run(root)
    except (OSError, ValueError, ArithmeticError, KeyError, IndexError) as exc:
        print(f"F07 run-simulation ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        "F07 SimPy replay: "
        f"runs={result['run_count']}; orders={result['result_row_count']}; "
        f"events={result['event_row_count']}; "
        f"completed={result['completed_orders']}"
    )
    return 0
