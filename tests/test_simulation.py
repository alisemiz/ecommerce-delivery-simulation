"""F07 real SimPy callbacks, boundary semantics and complete output evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from delivery_sim.simulation import replication_kpis, run_replication
from delivery_sim.simulation_outputs import load_inputs
from delivery_sim.statistical_analysis import sha256

ROOT = Path(__file__).resolve().parents[1]
BASE = {"pre_factor": 1.0, "transit_factor": 1.0}


def _fixture() -> pd.DataFrame:
    return pd.read_csv(ROOT / "tests/fixtures/F07_synthetic_three_orders.csv")


def _orders(
    arrivals: list[float],
    pre: list[float],
    transit: list[float],
    promised: list[float],
) -> pd.DataFrame:
    n = len(arrivals)
    return pd.DataFrame({
        "repeat_id": [0] * n, "order_index": list(range(1, n + 1)),
        "sim_id": [f"SYN-{i}" for i in range(1, n + 1)],
        "u_arrival": [0.5] * n, "u_pre": [0.5] * n,
        "u_transit": [0.5] * n, "u_promised": [0.5] * n,
        "gap_h": [arrivals[0], *np.diff(arrivals).tolist()],
        "arrival_h": arrivals, "pre_base_h": pre,
        "transit_base_h": transit, "promised_h": promised,
    })


def test_specification_three_order_fixture() -> None:
    results, events, wip = run_replication(_fixture(), "S0", BASE)
    kpis = replication_kpis(results, wip)
    assert results["handoff_h"].tolist() == [2, 5, 4]
    assert results["delivery_h"].tolist() == [5, 7, 5]
    assert results["total_h"].tolist() == [5, 6, 2]
    assert results["due_h"].tolist() == [6, 6, 5]
    assert results["late_h"].tolist() == [0, 1, 0]
    assert results["on_time"].tolist() == [1, 0, 0]
    assert (kpis["mean_total_h"], kpis["mean_late_h"]) == (13 / 3, 1 / 3)
    assert (kpis["on_time_count"], kpis["late_order_count"]) == (1, 2)
    assert kpis["positive_lateness_count"] == 1
    assert kpis["mean_late_among_late_orders_h"] == 0.5
    assert kpis["end_time_h"] == 7
    assert kpis["wip_area_order_hours"] == 13
    assert kpis["mean_wip"] == 13 / 7
    assert kpis["max_wip"] == 3
    assert len(events) == 9
    assert wip["final_wip"] == 0


def test_zero_duration_and_simultaneous_arrivals_have_no_artificial_wip() -> None:
    orders = _orders([0, 0, 0], [0, 0, 1], [0, 2, 0], [0, 3, 1])
    results, events, wip = run_replication(orders, "S0", BASE)
    assert results["delivery_h"].tolist() == [0, 2, 1]
    assert results["on_time"].tolist() == [0, 1, 0]
    assert wip["wip_area_order_hours"] == 3
    assert wip["max_wip"] == 2  # zero-lifetime order is never active
    assert events.loc[events["sim_id"] == "SYN-1", "event_type"].tolist() == [
        "arrival", "handoff", "delivery"
    ]
    assert events.loc[events["time_h"] == 0, "order_index"].tolist()[:3] == [1, 1, 1]


def test_parallel_order_can_finish_before_earlier_arrival() -> None:
    orders = _orders([0, 1], [10, 0], [0, 1], [20, 20])
    results, events, wip = run_replication(orders, "S0", BASE)
    assert results["delivery_h"].tolist() == [10, 2]
    assert events.loc[events["event_type"] == "delivery", "sim_id"].tolist() == [
        "SYN-2", "SYN-1"
    ]
    assert wip["end_time_h"] == 10
    assert wip["orders_delivered"] == 2
    assert wip["final_wip"] == 0


def test_all_zero_run_has_undefined_time_ratios() -> None:
    result, _, wip = run_replication(_orders([0], [0], [0], [0]), "S0", BASE)
    kpi = replication_kpis(result, wip)
    assert kpi["end_time_h"] == 0
    assert kpi["wip_area_order_hours"] == 0
    assert kpi["mean_wip"] is None
    assert kpi["throughput_orders_per_hour"] is None
    assert kpi["on_time_count"] == 0
    assert kpi["mean_late_among_late_orders_h"] == 0


def test_exact_fifth_second_sla_boundary_without_epsilon() -> None:
    orders = _orders([0], [5 / 3600], [0], [4 / 3600])
    result, _, _ = run_replication(
        orders, "S1", {"pre_factor": 0.8, "transit_factor": 1.0}
    )
    assert result.iloc[0]["on_time"] == 0
    assert result.iloc[0]["late_h"] == 0
    assert result.iloc[0]["delivery_h"] == pytest.approx(4 / 3600)


def test_independent_environments_and_scenario_monotonicity() -> None:
    source = _fixture()
    base, base_events, _ = run_replication(source, "S0", BASE)
    improved, improved_events, _ = run_replication(
        source, "S3", {"pre_factor": 0.8, "transit_factor": 0.8}
    )
    again, again_events, _ = run_replication(source, "S0", BASE)
    pd.testing.assert_frame_equal(base, again)
    pd.testing.assert_frame_equal(base_events, again_events)
    assert len(improved_events) == 9
    assert np.all(improved["total_h"].to_numpy() <= base["total_h"].to_numpy())
    assert np.allclose(improved["total_h"].to_numpy(), 0.8 * base["total_h"].to_numpy())
    assert improved["arrival_h"].tolist() == base["arrival_h"].tolist()
    assert improved["promised_h"].tolist() == base["promised_h"].tolist()


@pytest.mark.parametrize("column,value", [
    ("pre_base_h", -1), ("transit_base_h", float("inf")),
    ("promised_h", float("nan")), ("arrival_h", -1),
])
def test_invalid_duration_is_rejected(column: str, value: float) -> None:
    frame = _fixture()
    frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        run_replication(frame, "S0", BASE)


def test_duplicate_id_and_invalid_factor_are_rejected() -> None:
    frame = _fixture()
    frame.loc[1, "sim_id"] = frame.loc[0, "sim_id"]
    with pytest.raises(ValueError, match="unique sim_id"):
        run_replication(frame, "S0", BASE)
    with pytest.raises(ValueError, match="factors"):
        run_replication(_fixture(), "BAD", {"pre_factor": 1.2, "transit_factor": 1.0})


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1] / "data/metadata/F07_simulation_manifest.json"
    ).is_file(),
    reason="Özel gerçek veri/üretilmiş kanıt gerekli",
)
def test_f06_input_and_real_f07_outputs_match_manifests() -> None:
    frame, experiment, _ = load_inputs(ROOT)
    assert len(frame) == 30_000
    assert experiment["repeat_count"] == 30
    manifest = json.loads((ROOT / "data/metadata/F07_simulation_manifest.json").read_text(
        encoding="utf-8"
    ))
    entries = {item["relative_path"]: item for item in manifest["files"]}
    for relative, count in {
        "outputs/tables/simulation_results.csv": 120_000,
        "outputs/tables/F07_event_log.csv": 360_000,
        "outputs/tables/F07_replication_kpis.csv": 120,
        "outputs/tables/F07_reference_results.csv": 4_000,
    }.items():
        path = ROOT / relative
        assert entries[relative]["row_count"] == count
        assert entries[relative]["sha256"] == sha256(path)
    verification = json.loads((ROOT / "data/metadata/F07_verification.json").read_text(
        encoding="utf-8"
    ))
    assert verification["orders_verified"] == 120_000
    assert verification["on_time_flag_mismatches"] == 0


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1] / "outputs/tables/F07_reference_results.csv"
    ).is_file(),
    reason="Özel gerçek veri/üretilmiş kanıt gerekli",
)
def test_real_first_orders_and_reference_kpis_match_independent_vectors() -> None:
    rows = pd.read_csv(ROOT / "outputs/tables/F07_reference_results.csv").head(2)
    assert rows["sim_id"].tolist() == ["R00-O0001", "R00-O0002"]
    assert rows["handoff_h"].to_numpy() == pytest.approx([
        107.50222222222222, 128.96555555555554
    ])
    assert rows["delivery_h"].to_numpy() == pytest.approx([
        132.17027777777776, 250.84777777777776
    ])
    assert rows["on_time"].tolist() == [1, 1]
    kpis = pd.read_csv(ROOT / "outputs/tables/F07_reference_kpis.csv").set_index(
        "scenario_id"
    )
    assert kpis["mean_total_h"].tolist() == pytest.approx([
        323.7342688889, 307.8705971667, 274.8510868333, 258.9874151111
    ])
    assert kpis["on_time_count"].tolist() == [920, 928, 944, 949]
    assert kpis["max_wip"].tolist() == [916, 908, 895, 878]
    summary = pd.read_csv(ROOT / "outputs/tables/F07_scenario_summary.csv").set_index(
        "scenario_id"
    )
    assert summary["on_time_count"].tolist() == [27688, 27895, 28557, 28767]
    assert summary["mean_total_h_pooled_orders"].tolist() == pytest.approx([
        324.4710611851852, 308.5118826666667,
        275.5360274666667, 259.57684894814815,
    ])
