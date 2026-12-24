"""F03 diagnostics on the immutable, chronological training partition."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

VARIABLES = ("interarrival_h", "pre_carrier_h", "transit_h", "promised_h", "total_h", "late_h")
PRIMARY = ("interarrival_h", "pre_carrier_h", "transit_h", "promised_h")
PAIRS = ("pre_carrier_h", "transit_h", "promised_h")
EXPECTED_SHA = "18f2b3d03df13eccea308fb4d581bfeac0c3e2adb051ecf703e57061b8bd18a4"
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
MAX_BINS = 200


def sha256(path: Path) -> str:
    """Hash a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value):
    """Convert undefined/non-finite scalar results to JSON null."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def describe(values) -> dict:
    """Full-sample descriptive statistics; percentiles use NumPy linear interpolation."""
    a = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    a = a[np.isfinite(a)]
    total = len(values)
    n = len(a)
    zero = int(np.count_nonzero(a == 0))
    out = {
        "total_count": total,
        "valid_count": n,
        "missing_count": total - n,
        "zero_count": zero,
        "zero_rate": zero / n if n else None,
        "positive_count": int(np.count_nonzero(a > 0)),
    }
    fields = (
        "min",
        "max",
        "mean",
        "sample_std",
        "sample_variance",
        "median",
        "q1",
        "q3",
        "iqr",
        "p1",
        "p5",
        "p10",
        "p90",
        "p95",
        "p99",
        "coefficient_of_variation",
        "skewness",
        "excess_kurtosis",
    )
    if not n:
        return out | dict.fromkeys(fields)
    q = np.percentile(a, PERCENTILES, method="linear")
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n >= 2 else None
    out.update(
        {
            "min": finite(np.min(a)),
            "max": finite(np.max(a)),
            "mean": mean,
            "sample_std": finite(sd),
            "sample_variance": finite(np.var(a, ddof=1)) if n >= 2 else None,
            "median": finite(q[4]),
            "q1": finite(q[3]),
            "q3": finite(q[5]),
            "iqr": finite(q[5] - q[3]),
            "p1": finite(q[0]),
            "p5": finite(q[1]),
            "p10": finite(q[2]),
            "p90": finite(q[6]),
            "p95": finite(q[7]),
            "p99": finite(q[8]),
            "coefficient_of_variation": finite(sd / mean) if sd is not None and mean != 0 else None,
            "skewness": finite(stats.skew(a, bias=False)) if n >= 3 and np.ptp(a) else None,
            "excess_kurtosis": finite(stats.kurtosis(a, fisher=True, bias=False))
            if n >= 4 and np.ptp(a)
            else None,
        }
    )
    return out


def histogram(values) -> tuple[pd.DataFrame, dict]:
    """FD width, Sturges fallback and a fixed 200-bin display ceiling."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError("Histogram için geçerli gözlem yok.")
    lo, hi = float(np.min(a)), float(np.max(a))
    spread = hi - lo
    if spread == 0:
        edges = np.array([lo - 0.5, lo + 0.5])
        policy = "deterministic_constant"
    else:
        q1, q3 = np.percentile(a, [25, 75], method="linear")
        fd_width = 2 * (q3 - q1) * len(a) ** (-1 / 3)
        if len(a) >= 2 and fd_width > 0 and np.isfinite(fd_width):
            count = max(1, math.ceil(spread / fd_width))
            policy = "freedman_diaconis"
        else:
            count = max(1, math.ceil(math.log2(len(a)) + 1))
            policy = "sturges_fallback"
        if count > MAX_BINS:
            count = MAX_BINS
            policy += "_capped_200"
        edges = np.linspace(lo, hi, count + 1)
    freq, _ = np.histogram(a, bins=edges)
    widths = np.diff(edges)
    table = pd.DataFrame(
        {
            "bin_lower": edges[:-1],
            "bin_upper": edges[1:],
            "frequency": freq,
            "relative_frequency": freq / len(a),
            "density": freq / (len(a) * widths),
            "cumulative_frequency": np.cumsum(freq),
        }
    )
    if int(freq.sum()) != len(a) or not np.isclose(np.sum(table.density * widths), 1):
        raise ValueError("Histogram frekans veya yoğunluk değişmezi bozuldu.")
    return table, {
        "method": policy,
        "bin_count": len(freq),
        "bin_width": float(widths[0]),
        "density_area": float(np.sum(table.density * widths)),
    }


def ecdf(values) -> pd.DataFrame:
    """Exact right-continuous empirical CDF at distinct observed values."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError("ECDF için geçerli gözlem yok.")
    x, freq = np.unique(a, return_counts=True)
    cumulative = np.cumsum(freq)
    out = pd.DataFrame(
        {
            "observed_value": x,
            "frequency": freq,
            "cumulative_frequency": cumulative,
            "ecdf": cumulative / len(a),
        }
    )
    if not (np.all(np.diff(out.ecdf) >= 0) and out.ecdf.iloc[-1] == 1):
        raise ValueError("ECDF değişmezi bozuldu.")
    return out


def acf(values, lags: list[int]) -> pd.DataFrame:
    """Demeaned biased-denominator ACF, undefined for constant series."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    centered = a - np.mean(a) if len(a) else a
    denom = float(np.dot(centered, centered))
    return pd.DataFrame(
        {
            "lag": lags,
            "acf": [
                finite(np.dot(centered[:-lag], centered[lag:]) / denom)
                if lag > 0 and lag < len(a) and denom > 0
                else None
                for lag in lags
            ],
        }
    )


def calendar_counts(times: pd.Series, frequency: str) -> pd.DataFrame:
    """Cover every observed calendar bin and track partial-bin exposure."""
    t = pd.to_datetime(times)
    start, end = t.min(), t.max()
    periods = t.dt.to_period(frequency)
    first, last = start.to_period(frequency), end.to_period(frequency)
    idx = pd.period_range(first, last, freq=frequency)
    counts = periods.value_counts().reindex(idx, fill_value=0).sort_index()
    rows = []
    for period, count in counts.items():
        left, right = period.start_time, (period + 1).start_time
        overlap = max(pd.Timedelta(0), min(end, right) - max(start, left))
        exposure_h = overlap.total_seconds() / 3600
        full_h = (right - left).total_seconds() / 3600
        rows.append(
            {
                "period": str(period),
                "period_start": str(left),
                "count": int(count),
                "exposure_hours": exposure_h,
                "full_period_hours": full_h,
                "is_full_period": abs(exposure_h - full_h) < 1e-9,
                "orders_per_exposure_hour": count / exposure_h if exposure_h > 0 else None,
            }
        )
    return pd.DataFrame(rows)


def correlations(frame: pd.DataFrame) -> pd.DataFrame:
    """Pairwise complete Spearman and Pearson diagnostics."""
    rows = []
    for i, a in enumerate(PAIRS):
        for b in PAIRS[i + 1 :]:
            xy = frame[[a, b]].dropna()
            x, y = xy[a].to_numpy(), xy[b].to_numpy()
            if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                rho = p = r = None
            else:
                sr = stats.spearmanr(x, y)
                rho, p, r = (
                    finite(sr.statistic),
                    finite(sr.pvalue),
                    finite(stats.pearsonr(x, y).statistic),
                )
            rows.append(
                {
                    "variable_x": a,
                    "variable_y": b,
                    "paired_n": len(x),
                    "spearman_rho": rho,
                    "spearman_nominal_p": p,
                    "pearson_r": r,
                    "direction": "positive"
                    if rho is not None and rho > 0
                    else "negative"
                    if rho is not None and rho < 0
                    else "undefined_or_zero",
                    "abs_rho_ge_0_4": abs(rho) >= 0.4 if rho is not None else None,
                }
            )
    return pd.DataFrame(rows).astype(object).where(lambda table: pd.notna(table), None)


def read_training(root: Path) -> pd.DataFrame:
    """Reject any file other than the manifest-verified training partition."""
    path = root / "data/processed/orders_train.csv"
    manifest = json.loads(
        (root / "data/metadata/processed_manifest.json").read_text(encoding="utf-8")
    )
    item = next(
        x for x in manifest["files"] if x["relative_path"] == "data/processed/orders_train.csv"
    )
    if (
        sha256(path) != EXPECTED_SHA
        or item["sha256"] != EXPECTED_SHA
        or path.stat().st_size != item["file_size_bytes"]
    ):
        raise ValueError("Eğitim CSV hash/boyut uyumsuzluğu; analiz durduruldu.")
    frame = pd.read_csv(
        path, parse_dates=["purchase_timestamp", "carrier_timestamp", "delivery_timestamp"]
    )
    if len(frame) != 76215 or frame.shape[1] != 17 or list(frame.columns) != item["columns"]:
        raise ValueError("Eğitim CSV şema/satır uyumsuzluğu.")
    if not frame["split"].eq("train").all() or not frame["in_analysis_window"].all():
        raise ValueError("Eğitim dışı kayıt saptandı.")
    if frame.interarrival_h.notna().sum() != 76214 or not pd.isna(frame.interarrival_h.iloc[0]):
        raise ValueError("Eğitim geliş aralığı sayısı geçersiz.")
    if not frame.purchase_timestamp.is_monotonic_increasing:
        raise ValueError("Eğitim zaman sırası bozuk.")
    return frame


def write_csv(root: Path, name: str, frame: pd.DataFrame) -> Path:
    """Write a deterministic F03 CSV."""
    path = root / "outputs/tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g", na_rep="", lineterminator="\n")
    return path


def write_json(path: Path, payload: dict) -> None:
    """Write stable finite JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run(root: Path) -> dict:
    """Compute and save all training-only F03 diagnostics."""
    from delivery_sim.statistical_plots import create_plots

    frame = read_training(root)
    paths = []
    desc = {v: describe(frame[v]) for v in VARIABLES}
    paths.append(
        write_csv(
            root,
            "F03_descriptive_statistics.csv",
            pd.DataFrame.from_dict(desc, orient="index").rename_axis("variable").reset_index(),
        )
    )
    valid_sla = frame.on_time.dropna()
    sla = {
        "valid_count": len(valid_sla),
        "on_time_count": int(valid_sla.eq(1).sum()),
        "not_on_time_count": int(valid_sla.eq(0).sum()),
        "on_time_rate": float(valid_sla.mean()),
        "late_positive_count": int(frame.late_h.gt(0).sum()),
        "boundary_zero_late_not_on_time": int((frame.late_h.eq(0) & frame.on_time.eq(0)).sum()),
    }
    paths.append(write_csv(root, "F03_sla_summary.csv", pd.DataFrame([sla])))
    bins, ecdfs, hist_policy, zeros = {}, {}, {}, {}
    for v in VARIABLES:
        values = frame[v].dropna().to_numpy()
        bins[v], hist_policy[v] = histogram(values)
        ecdfs[v] = ecdf(values)
        zeros[v] = {
            "valid_count": len(values),
            "zero_count": int(np.count_nonzero(values == 0)),
            "positive_count": int(np.count_nonzero(values > 0)),
            "p0": float(np.mean(values == 0)),
            "positive_descriptive": describe(values[values > 0]),
            "full_descriptive": desc[v],
        }
    paths.append(
        write_csv(
            root,
            "F03_histogram_bins.csv",
            pd.concat([b.assign(variable=v) for v, b in bins.items()], ignore_index=True),
        )
    )
    paths.append(
        write_csv(
            root,
            "F03_ecdf.csv",
            pd.concat([e.assign(variable=v) for v, e in ecdfs.items()], ignore_index=True),
        )
    )
    corr = correlations(frame)
    paths.append(write_csv(root, "F03_correlations.csv", corr))
    times = frame.purchase_timestamp
    calendars = {
        label: calendar_counts(times, freq)
        for label, freq in (("hourly", "h"), ("daily", "D"), ("weekly", "W-SUN"), ("monthly", "M"))
    }
    arrival_rows = []
    for label, table in calendars.items():
        arrival_rows.append(table.assign(profile=label))
    hourly = calendars["hourly"]
    hourly["hour"] = pd.to_datetime(hourly.period_start).dt.hour
    hourly["weekday"] = pd.to_datetime(hourly.period_start).dt.weekday
    for name, key in (("hour_of_day", "hour"), ("weekday", "weekday")):
        grouped = hourly.groupby(key, sort=True).agg(
            count=("count", "sum"), exposure_hours=("exposure_hours", "sum")
        )
        rows = grouped.reset_index().rename(columns={key: "period"})
        rows["orders_per_exposure_hour"] = rows["count"] / rows["exposure_hours"]
        arrival_rows.append(
            rows.assign(
                profile=name, period_start="", full_period_hours=np.nan, is_full_period=np.nan
            )
        )
    grouped = (
        hourly.assign(day_type=np.where(hourly.weekday < 5, "weekday", "weekend"))
        .groupby("day_type")
        .agg(count=("count", "sum"), exposure_hours=("exposure_hours", "sum"))
    )
    rows = grouped.reset_index().rename(columns={"day_type": "period"})
    rows["orders_per_exposure_hour"] = rows["count"] / rows["exposure_hours"]
    arrival_rows.append(
        rows.assign(
            profile="day_type", period_start="", full_period_hours=np.nan, is_full_period=np.nan
        )
    )
    paths.append(
        write_csv(root, "F03_arrival_profiles.csv", pd.concat(arrival_rows, ignore_index=True))
    )
    dispersion = []
    for label in ("hourly", "daily"):
        a = calendars[label].loc[calendars[label].is_full_period, "count"].to_numpy(dtype=float)
        mean = float(np.mean(a))
        variance = float(np.var(a, ddof=1))
        dispersion.append(
            {
                "profile": label,
                "full_bin_count": len(a),
                "mean_count": mean,
                "sample_variance": variance,
                "variance_mean_ratio": variance / mean if mean else None,
                "zero_count_bins": int(np.count_nonzero(a == 0)),
            }
        )
    paths.append(write_csv(root, "F03_arrival_dispersion.csv", pd.DataFrame(dispersion)))
    acfs = {
        "interarrival_event": acf(frame.interarrival_h.dropna(), list(range(1, 51))),
        "hourly_calendar": acf(hourly["count"], list(range(1, 169))),
        "daily_calendar": acf(calendars["daily"]["count"], list(range(1, 51))),
    }
    paths.append(
        write_csv(
            root,
            "F03_autocorrelation.csv",
            pd.concat([a.assign(series=k) for k, a in acfs.items()], ignore_index=True),
        )
    )
    period_rows = []
    for label, key in (
        ("month", times.dt.to_period("M").astype(str)),
        ("weekday", times.dt.weekday.astype(str)),
    ):
        for period, group in frame.groupby(key, sort=True):
            for v in (
                "pre_carrier_h",
                "transit_h",
                "total_h",
                "promised_h",
                "late_h",
                "on_time",
                "interarrival_h",
            ):
                x = group[v].dropna()
                period_rows.append(
                    {
                        "profile": label,
                        "period": period,
                        "variable": v,
                        "n": len(x),
                        "mean": float(x.mean()),
                        "median": float(x.median()),
                        "p90": float(x.quantile(0.9)),
                        "p95": float(x.quantile(0.95)),
                    }
                )
    paths.append(write_csv(root, "F03_period_service.csv", pd.DataFrame(period_rows)))
    quartile = pd.qcut(frame.promised_h, 4, labels=False, duplicates="drop")
    qrows = []
    for q, group in frame.groupby(quartile):
        qrows.append(
            {
                "promised_quartile": int(q) + 1,
                "n": len(group),
                "promised_min_h": float(group.promised_h.min()),
                "promised_max_h": float(group.promised_h.max()),
                "promised_mean_h": float(group.promised_h.mean()),
                "pre_carrier_mean_h": float(group.pre_carrier_h.mean()),
                "transit_mean_h": float(group.transit_h.mean()),
                "total_mean_h": float(group.total_h.mean()),
                "on_time_rate": float(group.on_time.mean()),
                "late_mean_h": float(group.late_h.mean()),
            }
        )
    paths.append(write_csv(root, "F03_sla_quartiles.csv", pd.DataFrame(qrows)))
    post_split = int((frame.delivery_timestamp >= pd.Timestamp("2018-05-27 19:47:43")).sum())
    plot_paths = create_plots(root, frame, desc, bins, ecdfs, corr, acfs, calendars)
    summary = {
        "input": "data/processed/orders_train.csv",
        "input_sha256": EXPECTED_SHA,
        "partition": "train_only",
        "sample_count": len(frame),
        "interarrival_valid": int(frame.interarrival_h.count()),
        "unit": "hours",
        "descriptive": desc,
        "sla": sla,
        "zero_mass": zeros,
        "histogram_policy": {
            "rule": "FD; Sturges if IQR=0 or n<2; constant=one unit-width bin; cap=200",
            "by_variable": hist_policy,
        },
        "ecdf_policy": "distinct observed values; right-continuous cumulative frequency / n",
        "percentile_policy": (
            "numpy linear interpolation; ECDF inverse is first observed x with F_n(x)>=p"
        ),
        "moment_bias_policy": (
            "SciPy skew/kurtosis bias=False; variance ddof=1; excess kurtosis"
        ),
        "correlations": corr.to_dict(orient="records"),
        "autocorrelation": {
            k: a.loc[a.lag.isin([1, 5, 7, 10, 20, 24, 30, 50, 168])].to_dict(orient="records")
            for k, a in acfs.items()
        },
        "arrival_dispersion": dispersion,
        "sla_quartiles": qrows,
        "post_split_delivery_count": post_split,
        "risks": [
            "delivered-only selection",
            "long tails",
            "temporal nonstationarity",
            "event/calendar autocorrelation",
            "SLA dependence",
        ],
        "F04_candidates": [
            "exponential",
            "gamma",
            "lognormal",
            "weibull",
            "normal comparison only",
            "empirical",
            "zero-mass mixture",
            "deterministic if constant",
            "Poisson for fixed-interval counts only",
        ],
    }
    summary_path = root / "data/metadata/F03_statistical_summary.json"
    write_json(summary_path, summary)
    paths.append(summary_path)
    paths.extend(plot_paths)
    manifest = {"input_sha256": EXPECTED_SHA, "partition": "train_only", "files": []}
    for path in sorted(paths):
        entry = {
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        if path.suffix == ".csv":
            table = pd.read_csv(path)
            entry.update(
                {
                    "row_count": len(table),
                    "column_count": len(table.columns),
                    "columns": table.columns.tolist(),
                }
            )
        manifest["files"].append(entry)
    write_json(root / "data/metadata/F03_analysis_manifest.json", manifest)
    return summary


def main() -> int:
    """CLI entrypoint with a concise diagnostic error."""
    try:
        root = Path(__file__).resolve().parents[2]
        summary = run(root)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"F03 HATA: {exc}")
        return 1
    print(f"F03 PASS: eğitim={summary['sample_count']}, geliş={summary['interarrival_valid']}")
    return 0
