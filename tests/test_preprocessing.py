"""Synthetic F02 fixtures; no research result is hard-coded into these tests."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from delivery_sim.preprocessing import (
    PreprocessingError,
    apply_window_split,
    check_invariants,
    clean_orders,
    file_sha256,
    outlier_profile,
    select_window,
)


def row(
    order_id: str,
    *,
    status: str = "delivered",
    purchase: str = "2018-01-01 10:00:00",
    approval: str | None = None,
    carrier: str | None = None,
    delivery: str | None = None,
    estimated: str | None = None,
) -> dict[str, str]:
    purchase_time = pd.Timestamp(purchase) if purchase else pd.Timestamp("2018-01-01 10:00:00")
    if carrier is None:
        carrier = (purchase_time + pd.Timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    if approval is None:
        approval = (purchase_time + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    if delivery is None:
        carrier_time = pd.to_datetime(carrier, errors="coerce") if carrier else pd.NaT
        if pd.isna(carrier_time):
            carrier_time = purchase_time + pd.Timedelta(hours=2)
        delivery = (carrier_time + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    if estimated is None:
        estimated = (purchase_time.normalize() + pd.Timedelta(days=2)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    return {
        "order_id": order_id,
        "customer_id": f"synthetic-{order_id}",
        "order_status": status,
        "order_purchase_timestamp": purchase,
        "order_approved_at": approval,
        "order_delivered_carrier_date": carrier,
        "order_delivered_customer_date": delivery,
        "order_estimated_delivery_date": estimated,
    }


def clean(*rows: dict[str, str]) -> tuple[pd.DataFrame, list[dict], dict]:
    return clean_orders(pd.DataFrame(rows))


def test_valid_order_and_hours_and_total() -> None:
    frame, log, details = clean(row("a"))
    assert len(frame) == 1
    assert details["clean_count"] == 1
    assert sum(step["excluded_count"] for step in log) == 0
    assert frame.loc[0, "pre_carrier_h"] == 2
    assert frame.loc[0, "transit_h"] == 3
    assert frame.loc[0, "total_h"] == frame.loc[0, "direct_total_h"] == 5


def test_undelivered_excluded() -> None:
    frame, log, _ = clean(row("a"), row("b", status="canceled"))
    assert len(frame) == 1
    assert log[1]["rule"] == "C02"
    assert log[1]["excluded_count"] == 1


@pytest.mark.parametrize("value,kind", [("", "missing"), ("invalid", "invalid")])
def test_mandatory_date_excluded(value: str, kind: str) -> None:
    frame, log, details = clean(row("a"), row("b", carrier=value))
    assert len(frame) == 1
    assert log[2]["excluded_count"] == 1
    assert details["date_parse"]["order_delivered_carrier_date"][f"{kind}_count"] == 1


def test_missing_approval_does_not_exclude() -> None:
    frame, _, details = clean(row("a", approval=""))
    assert len(frame) == 1
    assert details["date_parse"]["order_approved_at"]["missing_count"] == 1


def test_negative_pre_carrier_excluded() -> None:
    frame, log, details = clean(row("a"), row("b", carrier="2018-01-01 09:00:00"))
    assert len(frame) == 1
    assert log[3]["excluded_count"] == 1
    assert details["C04"]["purchase_after_carrier"] == 1


def test_negative_transit_excluded() -> None:
    frame, log, details = clean(row("a"), row("b", delivery="2018-01-01 11:00:00"))
    assert len(frame) == 1
    assert log[3]["excluded_count"] == 1
    assert details["C04"]["carrier_after_delivery"] == 1


def test_zero_durations_preserved() -> None:
    frame, _, _ = clean(
        row("a", carrier="2018-01-01 10:00:00", delivery="2018-01-01 10:00:00")
    )
    assert frame.loc[0, "pre_carrier_h"] == 0
    assert frame.loc[0, "transit_h"] == 0
    assert frame.loc[0, "total_h"] == 0


def test_on_time_and_late() -> None:
    frame, _, _ = clean(
        row("a"),
        row("b", delivery="2018-01-05 00:00:00"),
    )
    by_id = frame.set_index("order_id")
    assert by_id.loc["a", "on_time"] == 1
    assert by_id.loc["a", "late_h"] == 0
    assert by_id.loc["b", "on_time"] == 0
    assert by_id.loc["b", "late_h"] == 24


def test_sla_last_second_and_exact_boundary() -> None:
    frame, _, _ = clean(
        row("a", delivery="2018-01-04 00:00:00"),
        row("b", delivery="2018-01-03 23:59:59"),
    )
    by_id = frame.set_index("order_id")
    assert by_id.loc["a", "on_time"] == 0
    assert by_id.loc["a", "late_h"] == 0
    assert by_id.loc["b", "on_time"] == 1


@pytest.mark.parametrize("estimated", ["", "bad-date"])
def test_missing_or_invalid_sla_is_na(estimated: str) -> None:
    frame, _, details = clean(row("a", estimated=estimated))
    assert len(frame) == 1
    assert details["C05"]["sla_invalid_count"] == 1
    assert pd.isna(frame.loc[0, "promised_h"])
    assert pd.isna(frame.loc[0, "late_h"])
    assert pd.isna(frame.loc[0, "on_time"])


def test_hour_precision_estimate_requires_decision() -> None:
    with pytest.raises(PreprocessingError, match="SLA ADR"):
        clean(row("a", estimated="2018-01-03 12:00:00"))


def test_deterministic_sort_and_simultaneous_orders() -> None:
    frame, _, _ = clean(
        row("z"),
        row("b", purchase="2018-01-01 09:00:00"),
        row("a"),
    )
    assert frame["order_id"].tolist() == ["b", "a", "z"]
    assert len(frame) == 3


def test_split_is_chronological_and_gaps_reset() -> None:
    raw = [
        row(f"o{i}", purchase=f"2018-01-0{i} 10:00:00", carrier=f"2018-01-0{i} 12:00:00")
        for i in range(1, 6)
    ]
    frame, _, _ = clean(*raw)
    result, train, validation, info = apply_window_split(
        frame, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-07")
    )
    assert len(train) + len(validation) == 5
    assert train["purchase_timestamp"].max() < validation["purchase_timestamp"].min()
    assert not set(train["order_id"]) & set(validation["order_id"])
    assert pd.isna(train["interarrival_h"].iloc[0])
    assert pd.isna(validation["interarrival_h"].iloc[0])
    assert train["interarrival_h"].iloc[1] == 24
    assert info["train_first_gap_na"] and info["validation_first_gap_na"]
    assert all(value == 0 for value in check_invariants(result, train, validation).values())


def test_same_timestamp_not_split_and_zero_gap_preserved() -> None:
    rows = [
        row("a", purchase="2018-01-01 09:00:00"),
        row("b", purchase="2018-01-01 10:00:00"),
        row("c", purchase="2018-01-01 10:00:00"),
        row("d", purchase="2018-01-01 11:00:00"),
    ]
    frame, _, _ = clean(*rows)
    result, train, validation, info = apply_window_split(
        frame, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-02")
    )
    assert {"b", "c"}.issubset(set(train["order_id"])) or {"b", "c"}.issubset(
        set(validation["order_id"])
    )
    assert info["zero_interarrival_count"] == 1
    assert result.loc[result["order_id"] == "c", "interarrival_h"].iloc[0] == 0


def test_cleaning_log_unique_exclusion_balance() -> None:
    frame, log, details = clean(
        row("a"),
        row("b", status="canceled"),
        row("c", carrier=""),
        row("d", carrier="2018-01-01 09:00:00"),
    )
    assert [step["excluded_count"] for step in log] == [0, 1, 1, 1, 0]
    assert details["raw_count"] == len(frame) + details["unique_excluded_count"] == 4


def test_exact_duplicate_and_conflict_handling() -> None:
    same = row("a")
    conflict = row("b", status="canceled")
    conflict["order_status"] = "delivered"
    conflict["order_delivered_customer_date"] = "2018-01-02 15:00:00"
    frame, log, details = clean(same, same, row("b"), conflict)
    assert len(frame) == 1
    assert log[0]["excluded_count"] == 3
    assert details["C01"]["exact_duplicate_extra_rows"] == 1
    assert details["C01"]["conflicting_id_count"] == 1


def test_long_but_valid_duration_is_kept() -> None:
    frame, _, _ = clean(row("a"), row("b", delivery="2018-08-01 15:00:00"))
    assert len(frame) == 2
    assert frame["total_h"].max() > 4000


def test_window_rule_and_boundary() -> None:
    rows = [
        row("jan", purchase="2018-01-20 10:00:00", carrier="2018-01-20 12:00:00"),
        row("feb1", purchase="2018-02-01 10:00:00", carrier="2018-02-01 12:00:00"),
        row("feb2", purchase="2018-02-15 10:00:00", carrier="2018-02-15 12:00:00"),
        row("mar1", purchase="2018-03-01 10:00:00", carrier="2018-03-01 12:00:00"),
        row("mar2", purchase="2018-03-15 10:00:00", carrier="2018-03-15 12:00:00"),
        row("apr", purchase="2018-04-10 10:00:00", carrier="2018-04-10 12:00:00"),
    ]
    raw = pd.DataFrame(rows)
    frame, _, _ = clean(*rows)
    start, end, _, info = select_window(
        frame, raw, min_monthly=2, min_share=0.5, max_gap_days=20, min_months=2
    )
    assert start == pd.Timestamp("2018-02-01")
    assert end == pd.Timestamp("2018-04-01")
    assert info["selected_count"] == 4
    result, _, _, _ = apply_window_split(frame, start, end)
    assert result.loc[result["order_id"] == "apr", "in_analysis_window"].iloc[0] == 0


def test_outlier_profile_keeps_all_values() -> None:
    frame, _, _ = clean(
        row("a"),
        row("b", purchase="2018-01-02 10:00:00", delivery="2018-08-01 15:00:00"),
        row("c", purchase="2018-01-03 10:00:00"),
    )
    result, _, _, _ = apply_window_split(
        frame, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-09-01")
    )
    stats = outlier_profile(result)
    assert int(stats.loc[stats["variable"] == "total_h", "n"].iloc[0]) == 3
    assert result["total_h"].max() > 4000


def test_raw_hash_unchanged_and_pure_result_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    path.write_text("synthetic,only\n", encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    first, first_log, first_details = clean(row("a"), row("b"))
    second, second_log, second_details = clean(row("a"), row("b"))
    pd.testing.assert_frame_equal(first, second)
    assert first_log == second_log
    assert first_details == second_details
    assert file_sha256(path) == before


def test_empty_and_insufficient_data_errors() -> None:
    with pytest.raises(PreprocessingError, match="boş"):
        clean_orders(pd.DataFrame())
    frame, _, _ = clean(row("a"))
    with pytest.raises(PreprocessingError, match="en az iki"):
        apply_window_split(frame, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-02"))
