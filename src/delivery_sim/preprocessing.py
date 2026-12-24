"""Deterministic, read-only preprocessing of the original Olist orders CSV."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATE_COLUMNS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
REQUIRED_COLUMNS = (
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
HOURS = pd.Timedelta(hours=1)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
RULE_VERSION = "F02-C01-C05-v1"
TOTAL_TOLERANCE_H = 1e-9


class PreprocessingError(Exception):
    """The source or derived data violate the documented F02 contract."""


def file_sha256(path: Path) -> str:
    """Hash bytes without changing the source file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _log_step(log: list[dict], rule: str, before: int, after: int, raw_n: int, reason: str) -> None:
    log.append(
        {
            "rule": rule,
            "before_count": before,
            "excluded_count": before - after,
            "after_count": after,
            "excluded_percent_of_raw": round(100 * (before - after) / raw_n, 6),
            "reason": reason,
        }
    )


def parse_dates(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse exact source format and count missing separately from malformed values."""
    missing_schema = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing_schema:
        raise PreprocessingError(f"Zorunlu ham sütun eksik: {', '.join(missing_schema)}")
    frame = raw.astype("string").fillna("").copy()
    profiles = {}
    for name in DATE_COLUMNS:
        if name not in frame:
            continue
        text = frame[name].str.strip()
        missing = text.eq("")
        parsed = pd.to_datetime(text.mask(missing), format=DATE_FORMAT, errors="coerce")
        invalid = ~missing & parsed.isna()
        frame[f"{name}_dt"] = parsed
        profiles[name] = {
            "missing_count": int(missing.sum()),
            "invalid_count": int(invalid.sum()),
            "valid_count": int(parsed.notna().sum()),
        }
    return frame, profiles


def clean_orders(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], dict]:
    """Apply C01–C05 in order; return all eligible orders without a date window."""
    if raw.empty:
        raise PreprocessingError("Ham CSV boş; temizleme yapılamaz")
    frame, date_profiles = parse_dates(raw)
    raw_n = len(frame)
    log: list[dict] = []

    # C01: remove every conflicting ID; keep the first exact copy of nonconflicting rows.
    ids = frame["order_id"].str.strip()
    blank_id = ids.eq("")
    source_columns = list(raw.columns)
    duplicates = frame.loc[ids.duplicated(keep=False) & ~blank_id, source_columns]
    conflicting_ids = set()
    if not duplicates.empty:
        for order_id, group in duplicates.groupby("order_id", sort=False):
            if len(group.drop_duplicates()) > 1:
                conflicting_ids.add(order_id)
    conflict = ids.isin(conflicting_ids)
    exact_extra = frame[source_columns].duplicated(keep="first") & ~blank_id & ~conflict
    c01_bad = blank_id | conflict | exact_extra
    c01_details = {
        "blank_id_rows": int(blank_id.sum()),
        "conflicting_id_count": len(conflicting_ids),
        "conflicting_id_rows": int(conflict.sum()),
        "exact_duplicate_extra_rows": int(exact_extra.sum()),
    }
    before = len(frame)
    frame = frame.loc[~c01_bad].copy()
    _log_step(log, "C01", before, len(frame), raw_n, "Boş ID, çelişkili ID veya ek tam tekrar")

    # C02: only delivered orders, without pretending that they represent all demand.
    status_counts = raw["order_status"].value_counts(dropna=False).sort_index().to_dict()
    before = len(frame)
    frame = frame.loc[frame["order_status"] == "delivered"].copy()
    _log_step(log, "C02", before, len(frame), raw_n, "order_status != delivered")

    # C03: mandatory dates only; approval and estimated dates do not remove a base order.
    mandatory = [
        "order_purchase_timestamp",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    ]
    missing_masks = [frame[name].str.strip().eq("") for name in mandatory]
    invalid_masks = [
        ~frame[name].str.strip().eq("") & frame[f"{name}_dt"].isna() for name in mandatory
    ]
    any_missing = pd.concat(missing_masks, axis=1).any(axis=1)
    any_invalid = pd.concat(invalid_masks, axis=1).any(axis=1)
    c03_details = {
        "rows_with_missing_mandatory": int(any_missing.sum()),
        "rows_with_invalid_mandatory": int(any_invalid.sum()),
        "overlap_rows": int((any_missing & any_invalid).sum()),
    }
    before = len(frame)
    frame = frame.loc[~(any_missing | any_invalid)].copy()
    _log_step(log, "C03", before, len(frame), raw_n, "Eksik/geçersiz zorunlu zaman")

    # C04: chronological source values are never swapped or made absolute.
    purchase = frame["order_purchase_timestamp_dt"]
    carrier = frame["order_delivered_carrier_date_dt"]
    delivery = frame["order_delivered_customer_date_dt"]
    bad_pre = purchase > carrier
    bad_transit = carrier > delivery
    c04_details = {
        "purchase_after_carrier": int(bad_pre.sum()),
        "carrier_after_delivery": int(bad_transit.sum()),
        "overlap_rows": int((bad_pre & bad_transit).sum()),
    }
    before = len(frame)
    frame = frame.loc[~(bad_pre | bad_transit)].copy()
    _log_step(log, "C04", before, len(frame), raw_n, "purchase > carrier veya carrier > delivery")
    if frame.empty:
        raise PreprocessingError("Temiz ana kohort boş")

    purchase = frame["order_purchase_timestamp_dt"]
    carrier = frame["order_delivered_carrier_date_dt"]
    delivery = frame["order_delivered_customer_date_dt"]
    estimate = frame["order_estimated_delivery_date_dt"]
    non_midnight = estimate.notna() & (
        (estimate.dt.hour != 0) | (estimate.dt.minute != 0) | (estimate.dt.second != 0)
    )
    if non_midnight.any():
        raise PreprocessingError(
            "Tahmini tarihlerde saat hassasiyeti görüldü: "
            f"{int(non_midnight.sum())}; SLA ADR gerekli"
        )
    deadline = estimate.dt.normalize() + pd.Timedelta(days=1)
    promised = (deadline - purchase) / HOURS
    sla_valid = estimate.notna() & promised.ge(0)
    _log_step(
        log,
        "C05",
        len(frame),
        len(frame),
        raw_n,
        "SLA uygunluğu işaretlendi; ana kohort daraltılmadı",
    )

    clean = pd.DataFrame(
        {
            "order_id": frame["order_id"].to_numpy(),
            "order_status": frame["order_status"].to_numpy(),
            "purchase_timestamp": purchase.to_numpy(),
            "carrier_timestamp": carrier.to_numpy(),
            "delivery_timestamp": delivery.to_numpy(),
            "estimated_delivery_date": estimate.to_numpy(),
            "pre_carrier_h": ((carrier - purchase) / HOURS).to_numpy(),
            "transit_h": ((delivery - carrier) / HOURS).to_numpy(),
            "direct_total_h": ((delivery - purchase) / HOURS).to_numpy(),
            "promised_h": promised.where(sla_valid).to_numpy(),
            "sla_valid": sla_valid.to_numpy(),
        }
    )
    clean["total_h"] = clean["pre_carrier_h"] + clean["transit_h"]
    clean["late_h"] = (clean["total_h"] - clean["promised_h"]).clip(lower=0)
    clean["on_time"] = pd.Series(pd.NA, index=clean.index, dtype="Int64")
    clean.loc[clean["sla_valid"], "on_time"] = (
        clean.loc[clean["sla_valid"], "total_h"]
        < clean.loc[clean["sla_valid"], "promised_h"]
    ).astype("int64")
    clean = clean.sort_values(["purchase_timestamp", "order_id"], kind="mergesort").reset_index(
        drop=True
    )
    clean["in_analysis_window"] = False
    clean["split"] = ""
    clean["interarrival_h"] = np.nan
    details = {
        "raw_count": raw_n,
        "date_parse": date_profiles,
        "raw_status_frequencies": {str(key): int(value) for key, value in status_counts.items()},
        "C01": c01_details,
        "C03": c03_details,
        "C04": c04_details,
        "C05": {
            "sla_valid_count": int(sla_valid.sum()),
            "sla_invalid_count": int((~sla_valid).sum()),
            "estimated_non_midnight_count": int(non_midnight.sum()),
        },
        "clean_count": len(clean),
        "unique_excluded_count": raw_n - len(clean),
    }
    if sum(step["excluded_count"] for step in log) != details["unique_excluded_count"]:
        raise PreprocessingError("Temizleme kayıt sayıları tutarsız")
    return clean, log, details


def select_window(
    clean: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    min_monthly: int = 1000,
    min_share: float = 0.90,
    max_gap_days: float = 7.0,
    min_months: int = 6,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame, dict]:
    """Apply the predeclared longest-contiguous-full-months coverage policy."""
    raw_dates = pd.to_datetime(
        raw["order_purchase_timestamp"], format=DATE_FORMAT, errors="coerce"
    ).dropna()
    if raw_dates.empty or clean.empty:
        raise PreprocessingError("Pencere seçimi için geçerli satın alma zamanı yok")
    first_month = raw_dates.min().to_period("M")
    last_month = raw_dates.max().to_period("M")
    months = pd.period_range(first_month, last_month, freq="M")
    raw_month = raw_dates.dt.to_period("M").value_counts()
    clean_month = clean["purchase_timestamp"].dt.to_period("M").value_counts()
    records = []
    for month in months:
        count = int(clean_month.get(month, 0))
        raw_count = int(raw_month.get(month, 0))
        start = month.start_time
        end = (month + 1).start_time
        dates = clean.loc[
            clean["purchase_timestamp"].dt.to_period("M") == month, "purchase_timestamp"
        ].sort_values()
        points = pd.concat([pd.Series([start]), dates.reset_index(drop=True), pd.Series([end])])
        max_gap = float(points.sort_values().diff().dt.total_seconds().max() / 86400)
        share = count / raw_count if raw_count else 0.0
        full_month = month not in {first_month, last_month}
        qualifies = (
            full_month and count >= min_monthly and share >= min_share and max_gap <= max_gap_days
        )
        records.append(
            {
                "month": str(month),
                "raw_count": raw_count,
                "clean_count": count,
                "clean_share": share,
                "max_gap_days_including_boundaries": max_gap,
                "full_month_candidate": full_month,
                "qualifies": qualifies,
            }
        )
    monthly = pd.DataFrame.from_records(records)
    runs: list[list[str]] = []
    current: list[str] = []
    for record in records:
        if record["qualifies"]:
            current.append(record["month"])
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    longest = sorted(runs, key=lambda run: (-len(run), run[0]))[0] if runs else []
    if len(longest) >= min_months:
        start = pd.Period(longest[0], freq="M").start_time
        end = (pd.Period(longest[-1], freq="M") + 1).start_time
        method = "longest_contiguous_qualifying_full_months"
    else:
        start = clean["purchase_timestamp"].min().normalize()
        end = clean["purchase_timestamp"].max().normalize() + pd.Timedelta(days=1)
        method = "fallback_all_eligible_period"
    chosen = (clean["purchase_timestamp"] >= start) & (clean["purchase_timestamp"] < end)
    if chosen.sum() < 2:
        raise PreprocessingError("Analiz penceresinde eğitim/doğrulama için yetersiz kayıt")
    info = {
        "start": start.isoformat(sep=" "),
        "end_exclusive": end.isoformat(sep=" "),
        "method": method,
        "selected_count": int(chosen.sum()),
        "outside_eligible_count": int((~chosen).sum()),
        "qualified_months": longest,
        "min_monthly": min_monthly,
        "min_share": min_share,
        "max_gap_days": max_gap_days,
        "min_months": min_months,
    }
    return start, end, monthly, info


def apply_window_split(
    clean: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split on a timestamp boundary; never create a cross-split arrival gap."""
    if start >= end:
        raise PreprocessingError("Geçersiz analiz pencere sınırı")
    result = clean.copy()
    in_window = result["purchase_timestamp"].ge(start) & result["purchase_timestamp"].lt(end)
    selected = result.loc[in_window].sort_values(
        ["purchase_timestamp", "order_id"], kind="mergesort"
    )
    if len(selected) < 2:
        raise PreprocessingError("Analiz penceresinde en az iki sipariş gerekli")
    timestamps = selected["purchase_timestamp"].reset_index(drop=True)
    boundaries = np.flatnonzero(timestamps.ne(timestamps.shift()).to_numpy())[1:]
    if len(boundaries) == 0:
        raise PreprocessingError("Tüm satın alma zamanları aynı; kronolojik ayrım yapılamaz")
    target = 0.8 * len(selected)
    cut = min(boundaries, key=lambda index: (abs(index - target), index))
    train_index = selected.index[:cut]
    validation_index = selected.index[cut:]
    result["in_analysis_window"] = in_window
    result.loc[train_index, "split"] = "train"
    result.loc[validation_index, "split"] = "validation"
    result["interarrival_h"] = np.nan
    for index in (train_index, validation_index):
        gaps = result.loc[index, "purchase_timestamp"].diff().dt.total_seconds() / 3600
        result.loc[index, "interarrival_h"] = gaps.to_numpy()
    train = result.loc[train_index].copy()
    validation = result.loc[validation_index].copy()
    if not train["purchase_timestamp"].max() < validation["purchase_timestamp"].min():
        raise PreprocessingError("Eğitim/doğrulama zaman sınırı çakışıyor")
    if set(train["order_id"]) & set(validation["order_id"]):
        raise PreprocessingError("Eğitim/doğrulama sipariş kimliği çakışıyor")
    split = {
        "train_count": len(train),
        "validation_count": len(validation),
        "train_fraction": len(train) / len(selected),
        "validation_fraction": len(validation) / len(selected),
        "train_first_purchase": train["purchase_timestamp"].min().isoformat(sep=" "),
        "train_last_purchase": train["purchase_timestamp"].max().isoformat(sep=" "),
        "validation_first_purchase": validation["purchase_timestamp"].min().isoformat(sep=" "),
        "validation_last_purchase": validation["purchase_timestamp"].max().isoformat(sep=" "),
        "boundary_exclusive_from_train": validation["purchase_timestamp"].min().isoformat(
            sep=" "
        ),
        "train_first_gap_na": bool(pd.isna(train["interarrival_h"].iloc[0])),
        "validation_first_gap_na": bool(pd.isna(validation["interarrival_h"].iloc[0])),
        "zero_interarrival_count": int(result.loc[in_window, "interarrival_h"].eq(0).sum()),
    }
    return result, train, validation, split


def check_invariants(clean: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Count invariant violations on real or synthetic processed orders."""
    tol = TOTAL_TOLERANCE_H
    numeric = [
        "pre_carrier_h",
        "transit_h",
        "total_h",
        "direct_total_h",
        "promised_h",
        "late_h",
        "interarrival_h",
    ]
    checked = clean[numeric].select_dtypes(include="number")
    valid_sla = clean["sla_valid"]
    selected = clean["in_analysis_window"]
    counts = {
        "negative_pre_carrier": int(clean["pre_carrier_h"].lt(0).sum()),
        "negative_transit": int(clean["transit_h"].lt(0).sum()),
        "negative_total": int(clean["total_h"].lt(0).sum()),
        "negative_interarrival": int(clean.loc[selected, "interarrival_h"].lt(0).sum()),
        "unexpected_interarrival_na": int(
            abs(clean.loc[selected, "interarrival_h"].isna().sum() - 2)
        ),
        "outside_interarrival_not_na": int(
            clean.loc[~selected, "interarrival_h"].notna().sum()
        ),
        "total_components_mismatch": int(
            ((clean["total_h"] - clean["pre_carrier_h"] - clean["transit_h"]).abs() > tol).sum()
        ),
        "total_direct_mismatch": int(
            ((clean["total_h"] - clean["direct_total_h"]).abs() > tol).sum()
        ),
        "negative_late": int(clean["late_h"].lt(0).sum()),
        "negative_promised_valid_sla": int(clean.loc[valid_sla, "promised_h"].lt(0).sum()),
        "invalid_on_time_value": int((~clean.loc[valid_sla, "on_time"].isin([0, 1])).sum()),
        "unexpected_sla_na": int(
            (clean.loc[valid_sla, ["promised_h", "late_h", "on_time"]].isna().any(axis=1)).sum()
        ),
        "invalid_sla_non_na": int(
            (clean.loc[~valid_sla, ["promised_h", "late_h", "on_time"]].notna().any(axis=1)).sum()
        ),
        "unexpected_base_na": int(
            clean[
                [
                    "order_id",
                    "purchase_timestamp",
                    "carrier_timestamp",
                    "delivery_timestamp",
                    "pre_carrier_h",
                    "transit_h",
                    "total_h",
                ]
            ]
            .isna()
            .any(axis=1)
            .sum()
        ),
        "nonfinite_numeric": int(np.isinf(checked.to_numpy(dtype=float)).sum()),
        "train_first_gap_not_na": int(not pd.isna(train["interarrival_h"].iloc[0])),
        "validation_first_gap_not_na": int(not pd.isna(validation["interarrival_h"].iloc[0])),
        "split_count_mismatch": int(len(train) + len(validation) != int(selected.sum())),
        "split_overlap": len(set(train["order_id"]) & set(validation["order_id"])),
        "split_time_overlap": int(
            not train["purchase_timestamp"].max() < validation["purchase_timestamp"].min()
        ),
    }
    if any(counts.values()):
        raise PreprocessingError(f"Matematiksel invariant ihlali: {counts}")
    return counts


def outlier_profile(clean: pd.DataFrame) -> pd.DataFrame:
    """Describe tails without deleting or winsorizing valid records."""
    names = ("interarrival_h", "pre_carrier_h", "transit_h", "total_h", "promised_h", "late_h")
    selected = clean.loc[clean["in_analysis_window"]]
    records = []
    for name in names:
        values = selected[name].dropna().astype(float)
        if values.empty:
            raise PreprocessingError(f"Aykırı değer incelemesi için {name} boş")
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        records.append(
            {
                "variable": name,
                "n": len(values),
                "min": float(values.min()),
                "max": float(values.max()),
                "median": float(median),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "p1": float(values.quantile(0.01)),
                "p99": float(values.quantile(0.99)),
                "zero_count": int(values.eq(0).sum()),
                "iqr_lower": float(lower),
                "iqr_upper": float(upper),
                "outside_iqr_fence_count": int(((values < lower) | (values > upper)).sum()),
            }
        )
    return pd.DataFrame.from_records(records)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        sep=",",
        na_rep="",
        date_format=DATE_FORMAT,
        float_format="%.17g",
        lineterminator="\n",
    )


def run_project_preprocessing() -> dict:
    """Verify source, build F02 artifacts, and update the model manifest idempotently."""
    root = Path(__file__).resolve().parents[2]
    plot_cache = root / "outputs" / "figures" / ".matplotlib-cache"
    plot_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(plot_cache)
    from delivery_sim.preprocessing_outputs import coverage_tables, make_figures

    raw_path = root / "data" / "raw" / "olist_orders_dataset.csv"
    source_path = root / "data" / "metadata" / "source.json"
    config_path = root / "config" / "model.json"
    if not raw_path.is_file():
        raise PreprocessingError("Ham Olist CSV bulunamadı")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    before_hash = file_sha256(raw_path)
    if before_hash != source["sha256"] or raw_path.stat().st_size != source["file_size_bytes"]:
        raise PreprocessingError("Ham CSV hash/boyut F01 kaynak kaydıyla uyuşmuyor")
    raw = pd.read_csv(raw_path, dtype="string", keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != source["columns"] or len(raw) != source["row_count"]:
        raise PreprocessingError("Ham CSV başlık/satır sayısı F01 kaynak kaydıyla uyuşmuyor")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    policy = config.get("window_policy")
    if policy is None:
        raise PreprocessingError("Pencere seçim politikası config/model.json içinde yok")
    clean, log, details = clean_orders(raw)
    start, end, monthly, window = select_window(clean, raw, **policy)
    existing_window = config.get("analysis_window", {})
    if config.get("status") == "preprocessed" and existing_window != {
        "start": window["start"],
        "end": window["end_exclusive"],
        "end_exclusive": True,
    }:
        raise PreprocessingError("Kayıtlı analiz penceresi yeniden hesaplanan pencereden farklı")
    clean, train, validation, split = apply_window_split(clean, start, end)
    invariants = check_invariants(clean, train, validation)
    outliers = outlier_profile(clean)
    log_frame = pd.DataFrame.from_records(log)
    tables = coverage_tables(raw, clean, monthly, start, end)
    tables["outlier_profile"] = outliers
    tables["cleaning_log"] = log_frame
    raw_dates = pd.to_datetime(raw["order_purchase_timestamp"], format=DATE_FORMAT, errors="coerce")
    selected = clean.loc[clean["in_analysis_window"]]
    summary = {
        "rule_version": RULE_VERSION,
        "raw_sha256_before": before_hash,
        "raw_count": details["raw_count"],
        "raw_purchase_min": raw_dates.min().isoformat(sep=" "),
        "raw_purchase_max": raw_dates.max().isoformat(sep=" "),
        "date_parse": details["date_parse"],
        "raw_status_frequencies": details["raw_status_frequencies"],
        "cleaning_steps": log,
        "independent_issue_counts": {key: details[key] for key in ("C01", "C03", "C04")},
        "clean_count": details["clean_count"],
        "unique_excluded_count": details["unique_excluded_count"],
        "sla": details["C05"],
        "window": window,
        "split": split,
        "invariant_violations": invariants,
        "zero_counts_in_window": {
            name: int(selected[name].eq(0).sum())
            for name in (
                "interarrival_h",
                "pre_carrier_h",
                "transit_h",
                "total_h",
                "promised_h",
                "late_h",
            )
        },
        "window_long_interarrival_over_7_days_count": int(
            selected["interarrival_h"].gt(7 * 24).sum()
        ),
        "outlier_profile": outliers.to_dict(orient="records"),
        "csv_policy": {
            "encoding": "utf-8",
            "delimiter": ",",
            "timestamp_format": DATE_FORMAT,
            "missing_value": "empty field",
            "float_format": "%.17g",
            "time_unit": "hours",
        },
    }
    if summary["raw_count"] != summary["clean_count"] + summary["unique_excluded_count"]:
        raise PreprocessingError("Ham/temiz/dışlanan kayıt dengesi bozuldu")
    if before_hash != file_sha256(raw_path):
        raise PreprocessingError("Ham veri işleme sırasında değişti")
    summary["raw_sha256_after"] = file_sha256(raw_path)

    processed_dir = root / "data" / "processed"
    metadata_dir = root / "data" / "metadata"
    table_dir = root / "outputs" / "tables"
    figure_dir = root / "outputs" / "figures"
    for directory in (processed_dir, metadata_dir, table_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    csv_frames = {
        processed_dir / "orders_clean.csv": clean,
        processed_dir / "orders_train.csv": train,
        processed_dir / "orders_validation.csv": validation,
        processed_dir / "cleaning_log.csv": log_frame,
    }
    for name, table in tables.items():
        csv_frames[table_dir / f"{name}.csv"] = table
    for path, frame in csv_frames.items():
        _write_csv(path, frame)
    figure_paths = make_figures(clean, log_frame, tables, start, end, figure_dir)
    summary_path = metadata_dir / "preprocessing_summary.json"
    split_path = metadata_dir / "split_summary.json"
    _write_json(summary_path, summary)
    _write_json(
        split_path,
        {
            "analysis_window": window,
            "split": split,
            "first_gap_na_per_split": True,
            "purchase_boundary_rule": "train max < validation min; equal timestamps never split",
        },
    )
    config.update(
        {
            "status": "preprocessed",
            "data_source": {
                "name": source["dataset_name"],
                "url": source["source_url"],
                "version": source["dataset_version"],
                "raw_sha256": before_hash,
            },
            "cohort": (
                "order_status == delivered; valid purchase/carrier/delivery; "
                "purchase <= carrier <= delivery"
            ),
            "analysis_window": {
                "start": window["start"],
                "end": window["end_exclusive"],
                "end_exclusive": True,
            },
            "split_boundary": split["boundary_exclusive_from_train"],
            "sla_policy": (
                "estimated calendar day through 23:59:59; deadline next midnight; "
                "on_time when delivery < deadline"
            ),
            "preserve_zero_durations": True,
            "cleaning_rules_version": RULE_VERSION,
        }
    )
    _write_json(config_path, config)
    files = []
    for path in [*csv_frames, summary_path, split_path, config_path, *figure_paths]:
        item = {
            "relative_path": path.relative_to(root).as_posix(),
            "file_size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        if path in csv_frames:
            frame = csv_frames[path]
            item["row_count"] = len(frame)
            item["column_count"] = len(frame.columns)
            item["columns"] = list(frame.columns)
            missing = frame.replace("", pd.NA).isna().sum()
            item["missing_counts"] = {name: int(n) for name, n in missing.items()}
        files.append(item)
    _write_json(
        metadata_dir / "processed_manifest.json",
        {
            "raw_sha256": before_hash,
            "rule_version": RULE_VERSION,
            "files": files,
            "self_hash_excluded": "Manifest does not hash itself to avoid recursion",
        },
    )
    if before_hash != file_sha256(raw_path):
        raise PreprocessingError("Ham veri çıktı üretimi sırasında değişti")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run F02 processing with the checked-in source manifest."""
    parser = argparse.ArgumentParser(description="Olist ham siparişlerini F02 için işle")
    parser.parse_args(argv)
    try:
        summary = run_project_preprocessing()
    except (PreprocessingError, OSError, ValueError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2
    print(
        f"F02 ön işleme PASS: temiz={summary['clean_count']}, "
        f"pencere={summary['window']['selected_count']}, "
        f"eğitim={summary['split']['train_count']}, "
        f"doğrulama={summary['split']['validation_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
