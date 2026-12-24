"""Aggregate coverage tables and exploratory F02 data-quality figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Sans"


def coverage_tables(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    monthly: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """Compare raw purchases and cleaned delivered orders over calendar time."""
    raw_purchase = pd.to_datetime(
        raw["order_purchase_timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    ).dropna()
    clean_purchase = clean["purchase_timestamp"]
    month = monthly.copy()
    delivered = raw.loc[raw["order_status"] == "delivered"].copy()
    delivered_month = pd.to_datetime(
        delivered["order_purchase_timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    ).dt.to_period("M")
    month["raw_delivered_count"] = (
        month["month"].map(delivered_month.astype(str).value_counts()).fillna(0).astype(int)
    )
    for name, label in (
        ("order_delivered_carrier_date", "carrier"),
        ("order_delivered_customer_date", "delivery"),
    ):
        text = delivered[name].astype("string").fillna("").str.strip()
        parsed = pd.to_datetime(text.mask(text.eq("")), format="%Y-%m-%d %H:%M:%S", errors="coerce")
        bad = parsed.isna()
        counts = delivered_month[bad].astype(str).value_counts()
        month[f"{label}_missing_or_invalid_count"] = (
            month["month"].map(counts).fillna(0).astype(int)
        )
        month[f"{label}_missing_or_invalid_rate"] = np.where(
            month["raw_delivered_count"] > 0,
            month[f"{label}_missing_or_invalid_count"] / month["raw_delivered_count"],
            np.nan,
        )
    month["in_selected_window"] = month["month"].map(
        lambda value: start.to_period("M") <= pd.Period(value, freq="M") < end.to_period("M")
    )

    def count_by(period: str, label: str) -> pd.DataFrame:
        raw_counts = raw_purchase.dt.to_period(period).value_counts()
        clean_counts = clean_purchase.dt.to_period(period).value_counts()
        index = pd.period_range(
            raw_purchase.min().to_period(period), raw_purchase.max().to_period(period)
        )
        return pd.DataFrame(
            {
                label: [str(item) for item in index],
                "raw_count": raw_counts.reindex(index, fill_value=0).to_numpy(),
                "clean_count": clean_counts.reindex(index, fill_value=0).to_numpy(),
            }
        )

    yearly = count_by("Y", "year")
    weekly = count_by("W-SUN", "week")
    daily = count_by("D", "day")
    selected = clean.loc[clean["in_analysis_window"], "purchase_timestamp"]
    weekday = pd.DataFrame(
        {
            "weekday_number_monday_zero": range(7),
            "weekday_tr": ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"],
            "order_count": selected.dt.dayofweek.value_counts()
            .reindex(range(7), fill_value=0)
            .to_numpy(),
        }
    )
    hour = pd.DataFrame(
        {
            "hour": range(24),
            "order_count": selected.dt.hour.value_counts()
            .reindex(range(24), fill_value=0)
            .to_numpy(),
        }
    )
    return {
        "yearly_coverage": yearly,
        "monthly_coverage": month,
        "weekly_coverage": weekly,
        "daily_coverage": daily,
        "weekday_profile": weekday,
        "hour_profile": hour,
    }


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": "delivery-sim F02"})
    plt.close(fig)


def make_figures(
    clean: pd.DataFrame,
    log: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    figure_dir: Path,
) -> list[Path]:
    """Render F02 coverage, split, box and exploratory histogram evidence."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["Ham", "Temiz teslim edilmiş"], [int(log.iloc[0]["before_count"]), len(clean)])
    ax.set(title="Temizleme öncesi ve sonrası sipariş sayısı", ylabel="Sipariş sayısı")
    path = figure_dir / "cleaning_counts.png"
    _save(fig, path)
    paths.append(path)

    month = tables["monthly_coverage"]
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(month))
    ax.plot(x, month["raw_count"], label="Ham sipariş")
    ax.plot(x, month["clean_count"], label="Temiz teslim edilmiş")
    ax.axvspan(
        int(month.index[month["month"] == str(start.to_period("M"))][0]),
        int(month.index[month["month"] == str((end - pd.Timedelta(days=1)).to_period("M"))][0]),
        color="lightgreen",
        alpha=0.25,
        label="Analiz penceresi",
    )
    tick_step = max(1, len(x) // 12)
    ax.set_xticks(x[::tick_step], month["month"].iloc[::tick_step], rotation=45)
    ax.set(title="Aylık sipariş kapsaması", xlabel="Satın alma ayı", ylabel="Sipariş sayısı")
    ax.legend()
    path = figure_dir / "monthly_coverage.png"
    _save(fig, path)
    paths.append(path)

    for name, x_col, label, title, path_name in (
        (
            "weekday_profile",
            "weekday_tr",
            "Haftanın günü",
            "Haftanın gününe göre geliş",
            "weekday.png",
        ),
        ("hour_profile", "hour", "Günün saati", "Günün saatine göre geliş", "hour.png"),
    ):
        table = tables[name]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(table[x_col], table["order_count"])
        ax.set(title=title, xlabel=label, ylabel="Sipariş sayısı")
        path = figure_dir / path_name
        _save(fig, path)
        paths.append(path)

    labels = {
        "interarrival_h": "Siparişler arası geliş süresi",
        "pre_carrier_h": "Kargo öncesi toplam süre",
        "transit_h": "Taşıma dahil toplam süre",
        "total_h": "Toplam teslimat süresi",
        "promised_h": "Vaat edilen teslimat süresi",
        "late_h": "Gecikme süresi",
    }
    selected = clean.loc[clean["in_analysis_window"]]
    for name, title in labels.items():
        values = selected[name].dropna().to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(values, bins=60, edgecolor="white", linewidth=0.2)
        ax.set(
            title=f"Keşifsel histogram: {title}",
            xlabel="Süre (saat)",
            ylabel="Gözlem sayısı",
        )
        path = figure_dir / f"hist_{name}.png"
        _save(fig, path)
        paths.append(path)
    for name in ("pre_carrier_h", "transit_h", "total_h"):
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.boxplot(selected[name].dropna().to_numpy(dtype=float), vert=False)
        ax.set(title=f"Kutu grafiği: {labels[name]}", xlabel="Süre (saat)", yticks=[])
        path = figure_dir / f"box_{name}.png"
        _save(fig, path)
        paths.append(path)

    selected_month = selected.copy()
    selected_month["month"] = selected_month["purchase_timestamp"].dt.to_period("M").astype(str)
    counts = selected_month.groupby(["month", "split"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    counts.reindex(columns=["train", "validation"], fill_value=0).rename(
        columns={"train": "Eğitim", "validation": "Doğrulama"}
    ).plot.bar(
        stacked=True, ax=ax, color=["steelblue", "darkorange"]
    )
    ax.set(
        title="Kronolojik eğitim ve doğrulama ayrımı",
        xlabel="Satın alma ayı",
        ylabel="Sipariş sayısı",
    )
    ax.legend(title="Bölüm")
    path = figure_dir / "split_timeline.png"
    _save(fig, path)
    paths.append(path)
    return paths
