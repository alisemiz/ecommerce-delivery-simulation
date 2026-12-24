"""Synthetic CSV fixtures only; no assertion uses research observations."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from delivery_sim.data_validation import DataValidationError, sha256_file, validate_csv

HEADER = [
    "order_id",
    "customer_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
ROW = [
    "synthetic-order-1",
    "synthetic-customer-1",
    "delivered",
    "2018-01-01 10:00:00",
    "2018-01-01 11:00:00",
    "2018-01-02 10:00:00",
    "2018-01-03 10:00:00",
    "2018-01-04 00:00:00",
]


def write_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> None:
    """Write a small, explicitly synthetic input fixture."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER if header is None else header)
        writer.writerows(rows)


def test_valid_csv(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [ROW])
    result = validate_csv(path)
    assert result["verification_status"] == "PASS"
    assert result["schema"]["valid"]
    assert result["order_id"]["is_unique"]
    assert result["dates"]["order_purchase_timestamp"]["valid_count"] == 1


def test_missing_required_column(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [[value for i, value in enumerate(ROW) if i != 2]], HEADER[:2] + HEADER[3:])
    result = validate_csv(path)
    assert result["verification_status"] == "FAIL"
    assert result["schema"]["missing_required_columns"] == ["order_status"]


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    path.write_bytes(b"")
    with pytest.raises(DataValidationError, match="boş"):
        validate_csv(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="bulunamadı"):
        validate_csv(tmp_path / "missing.csv")


def test_invalid_date_is_counted(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    row = ROW.copy()
    row[3] = "not-a-date"
    write_csv(path, [row])
    result = validate_csv(path)
    assert result["dates"]["order_purchase_timestamp"]["invalid_count"] == 1
    assert result["chronology"]["purchase_after_carrier"]["uncheckable"] == 1


def test_missing_date_is_counted(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    row = ROW.copy()
    row[5] = ""
    write_csv(path, [row])
    result = validate_csv(path)
    assert result["dates"]["order_delivered_carrier_date"]["missing_count"] == 1
    assert result["columns"]["order_delivered_carrier_date"]["missing_percent"] == 100


def test_duplicate_order_id(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [ROW, ROW])
    result = validate_csv(path)["order_id"]
    assert result["duplicate_id_count"] == 1
    assert result["duplicate_excess_rows"] == 1
    assert result["exact_duplicate_rows"] == 1
    assert result["conflicting_id_count"] == 0


def test_conflicting_order_id(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    second = ROW.copy()
    second[2] = "canceled"
    write_csv(path, [ROW, second])
    result = validate_csv(path)["order_id"]
    assert result["duplicate_id_count"] == 1
    assert result["exact_duplicate_rows"] == 0
    assert result["conflicting_id_count"] == 1
    assert result["conflicting_id_rows"] == 2


def test_sha256_matches_raw_bytes(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [ROW])
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha256_file(path) == expected
    assert validate_csv(path)["sha256"] == expected


def test_row_and_column_counts(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    second = ROW.copy()
    second[0] = "synthetic-order-2"
    write_csv(path, [ROW, second])
    result = validate_csv(path)
    assert result["row_count"] == 2
    assert result["well_formed_row_count"] == 2
    assert result["column_count"] == 8
    assert result["order_status_frequencies"] == {"delivered": 2}


def test_raw_bytes_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [ROW])
    before = path.read_bytes()
    validate_csv(path)
    assert path.read_bytes() == before


def test_deterministic_result(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    write_csv(path, [ROW])
    first = validate_csv(path)
    second = validate_csv(path)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_chronology_direction(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    row = ROW.copy()
    row[7] = "2017-12-31 00:00:00"
    write_csv(path, [row])
    assert validate_csv(path)["chronology"]["estimated_before_purchase"]["anomalies"] == 1


def test_cli_missing_file_has_nonzero_exit(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "delivery_sim",
            "validate-data",
            "--file",
            str(tmp_path / "missing.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "HATA:" in result.stderr
