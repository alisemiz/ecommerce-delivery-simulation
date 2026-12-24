"""Read-only validation of an original order-level CSV file."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REQUIRED_COLUMNS = (
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
OPTIONAL_COLUMNS = ("customer_id", "order_approved_at")
DATE_COLUMNS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
CHRONOLOGY_PAIRS = {
    "purchase_after_carrier": ("order_purchase_timestamp", "order_delivered_carrier_date"),
    "carrier_after_delivery": (
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    ),
    "purchase_after_delivery": (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
    ),
    "approval_before_purchase": ("order_approved_at", "order_purchase_timestamp"),
    "estimated_before_purchase": (
        "order_estimated_delivery_date",
        "order_purchase_timestamp",
    ),
}


class DataValidationError(Exception):
    """The input cannot be read as a usable CSV file."""


def sha256_file(path: Path) -> str:
    """Hash the source bytes without changing the file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _date_profile() -> dict:
    return {"valid_count": 0, "invalid_count": 0, "missing_count": 0, "min": None, "max": None}


def _add_date(profile: dict, raw: str) -> datetime | None:
    if not raw.strip():
        profile["missing_count"] += 1
        return None
    try:
        value = datetime.fromisoformat(raw.strip())
    except ValueError:
        profile["invalid_count"] += 1
        return None
    profile["valid_count"] += 1
    text = value.isoformat(sep=" ")
    if profile["min"] is None or text < profile["min"]:
        profile["min"] = text
    if profile["max"] is None or text > profile["max"]:
        profile["max"] = text
    return value


def validate_csv(path: Path) -> dict:
    """Profile raw CSV records; do not filter, sort, or rewrite observations."""
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"Ham veri dosyası bulunamadı: {path.name}")
    size_before = path.stat().st_size
    if size_before == 0:
        raise DataValidationError(f"Ham veri dosyası boş: {path.name}")
    digest_before = sha256_file(path)
    with path.open("rb") as handle:
        prefix = handle.read(8192)
    encoding = "utf-8-sig" if prefix.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        sample = prefix.decode(encoding)
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except (UnicodeDecodeError, csv.Error) as exc:
        raise DataValidationError(f"Kodlama veya CSV ayırıcı çözümlenemedi: {exc}") from exc

    row_count = 0
    well_formed = 0
    blank_rows = 0
    malformed_rows = 0
    missing = Counter()
    statuses = Counter()
    id_counts = Counter()
    id_first = {}
    conflicting_ids = set()
    seen_rows = set()
    exact_duplicate_rows = 0
    date_profiles = {name: _date_profile() for name in DATE_COLUMNS}
    chronology = {key: {"checked": 0, "anomalies": 0, "uncheckable": 0} for key in CHRONOLOGY_PAIRS}
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter, strict=True)
            header = next(reader, None)
            if not header:
                raise DataValidationError(f"CSV başlığı yok: {path.name}")
            duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
            if duplicates:
                raise DataValidationError(f"Tekrarlanan CSV başlığı: {', '.join(duplicates)}")
            for row in reader:
                row_count += 1
                if not row or all(not cell.strip() for cell in row):
                    blank_rows += 1
                    continue
                if len(row) != len(header):
                    malformed_rows += 1
                    continue
                well_formed += 1
                raw_tuple = tuple(row)
                if raw_tuple in seen_rows:
                    exact_duplicate_rows += 1
                else:
                    seen_rows.add(raw_tuple)
                record = dict(zip(header, row, strict=True))
                for name, value in record.items():
                    if not value.strip():
                        missing[name] += 1
                order_id = record.get("order_id", "").strip()
                if order_id:
                    id_counts[order_id] += 1
                    if order_id in id_first and id_first[order_id] != raw_tuple:
                        conflicting_ids.add(order_id)
                    else:
                        id_first.setdefault(order_id, raw_tuple)
                if "order_status" in record:
                    statuses[record["order_status"].strip() or "<MISSING>"] += 1
                parsed = {}
                for name in DATE_COLUMNS:
                    if name in record:
                        parsed[name] = _add_date(date_profiles[name], record[name])
                for key, (left, right) in CHRONOLOGY_PAIRS.items():
                    check = chronology[key]
                    first, second = parsed.get(left), parsed.get(right)
                    if first is None or second is None:
                        check["uncheckable"] += 1
                        continue
                    try:
                        is_anomaly = (
                            first < second
                            if key in {"approval_before_purchase", "estimated_before_purchase"}
                            else first > second
                        )
                    except TypeError:
                        check["uncheckable"] += 1
                        continue
                    check["checked"] += 1
                    check["anomalies"] += int(is_anomaly)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError(f"CSV okuma hatası: {exc}") from exc

    errors = []
    missing_required = sorted(set(REQUIRED_COLUMNS) - set(header))
    if missing_required:
        errors.append(f"Zorunlu sütun eksik: {', '.join(missing_required)}")
    if row_count == 0:
        errors.append("Başlık dışında veri satırı yok")
    if blank_rows or malformed_rows:
        errors.append(f"Boş veya bozuk satır: {blank_rows} boş, {malformed_rows} bozuk")
    columns = {}
    for name in header:
        profile = date_profiles.get(name)
        nonmissing = well_formed - missing[name]
        observed_type = "empty" if nonmissing == 0 else "text"
        if profile and nonmissing:
            observed_type = (
                "ISO-like datetime text"
                if profile["invalid_count"] == 0
                else "mixed/invalid datetime text"
            )
        columns[name] = {
            "observed_type": observed_type,
            "missing_count": missing[name],
            "missing_percent": round(100 * missing[name] / well_formed, 6) if well_formed else None,
            "entirely_empty": nonmissing == 0,
        }
    duplicate_ids = {key: count for key, count in id_counts.items() if count > 1}
    result = {
        "verification_status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "file_name": path.name,
        "file_size_bytes": size_before,
        "sha256": digest_before,
        "encoding": encoding,
        "delimiter": delimiter,
        "row_count": row_count,
        "well_formed_row_count": well_formed,
        "column_count": len(header),
        "header": header,
        "blank_row_count": blank_rows,
        "malformed_row_count": malformed_rows,
        "schema": {
            "required_columns": list(REQUIRED_COLUMNS),
            "missing_required_columns": missing_required,
            "optional_columns_present": [name for name in OPTIONAL_COLUMNS if name in header],
            "valid": not missing_required,
        },
        "columns": columns,
        "order_id": {
            "nonempty_count": sum(id_counts.values()),
            "unique_nonempty_count": len(id_counts),
            "duplicate_id_count": len(duplicate_ids),
            "duplicate_excess_rows": sum(count - 1 for count in duplicate_ids.values()),
            "exact_duplicate_rows": exact_duplicate_rows,
            "conflicting_id_count": len(conflicting_ids),
            "conflicting_id_rows": sum(id_counts[key] for key in conflicting_ids),
            "is_unique": not duplicate_ids and missing.get("order_id", 0) == 0,
        },
        "order_status_frequencies": dict(sorted(statuses.items())),
        "dates": {name: date_profiles[name] for name in DATE_COLUMNS if name in header},
        "chronology": chronology,
    }
    if path.stat().st_size != size_before or sha256_file(path) != digest_before:
        raise DataValidationError("Ham veri doğrulama sırasında değişti")
    return result


def main(argv: list[str] | None = None) -> int:
    """Validate a CSV and optionally write deterministic JSON evidence."""
    parser = argparse.ArgumentParser(description="Ham Olist sipariş CSV doğrulaması")
    parser.add_argument("--file", type=Path, help="Ham CSV dosyası")
    parser.add_argument("--output", type=Path, help="JSON doğrulama çıktısı")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    path = args.file or root / "data" / "raw" / "olist_orders_dataset.csv"
    output = args.output or (
        root / "data" / "metadata" / "raw_validation.json" if args.file is None else None
    )
    try:
        result = validate_csv(path)
        if output:
            output.write_text(
                json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
    except (DataValidationError, OSError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2
    print(
        f"Ham CSV doğrulaması: {result['verification_status']}; "
        f"satır={result['row_count']}, sütun={result['column_count']}"
    )
    if result["errors"]:
        for error in result["errors"]:
            print(f"HATA: {error}", file=sys.stderr)
    return 0 if result["verification_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
