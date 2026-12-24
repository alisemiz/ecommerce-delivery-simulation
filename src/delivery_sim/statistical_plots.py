"""Deterministic Turkish F03 diagnostic figures."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(
    Path(__file__).resolve().parents[2] / "outputs/figures/.matplotlib-cache"
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#145c8e"
ORANGE = "#d07825"


def create_plots(root: Path, frame, desc, bins, ecdfs, corr, acfs, calendars) -> list[Path]:
    """Save full and zoom histograms plus ECDF, dependence, ACF and arrival plots."""
    out = root / "outputs/figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 100})
    paths = []

    def save(name):
        path = out / name
        plt.tight_layout()
        plt.savefig(path, dpi=220, metadata={"Software": "delivery-sim F03"})
        plt.close()
        paths.append(path)

    titles = {
        "interarrival_h": "Siparişler arası geliş",
        "pre_carrier_h": "Sipariş–kargo devri",
        "transit_h": "Kargodan teslimata",
        "promised_h": "Vaat edilen teslimat",
        "total_h": "Toplam teslimat",
        "late_h": "Gecikme",
    }
    for variable, title in titles.items():
        x = frame[variable].dropna().to_numpy(dtype=float)
        b = bins[variable]
        edges = np.r_[b.bin_lower.to_numpy(), b.bin_upper.iloc[-1]]
        for mode in ("full", "p99"):
            fig, ax = plt.subplots(figsize=(9, 5))
            if mode == "full":
                ax.hist(x, bins=edges, color=BLUE, alpha=0.8)
                ax.set_title(f"{title}: tam aralık (N={len(x):,})")
            else:
                p99 = desc[variable]["p99"]
                visible = x[x <= p99]
                omitted = len(x) - len(visible)
                ax.hist(
                    visible, bins=min(80, max(1, int(np.sqrt(len(visible))))), color=BLUE, alpha=0.8
                )
                ax.set_title(f"{title}: P99 yakın görünüm (N={len(x):,}; dışarıda={omitted:,})")
            ax.set_xlabel("Süre (saat)")
            ax.set_ylabel("Sipariş sayısı")
            save(f"F03_hist_{variable}_{mode}.png")
        e = ecdfs[variable]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.step(
            np.r_[e.observed_value.iloc[0], e.observed_value],
            np.r_[0, e.ecdf],
            where="post",
            color=BLUE,
        )
        for label in ("median", "p90", "p95", "p99"):
            ax.axvline(
                desc[variable][label],
                linestyle="--",
                linewidth=0.9,
                label=f"{label.upper()}: {desc[variable][label]:.2f} sa",
            )
        ax.set(
            xlabel="Süre (saat)",
            ylabel="Ampirik olasılık",
            ylim=(0, 1.02),
            title=f"{title}: basamak ECDF (N={len(x):,})",
        )
        ax.legend(fontsize=8)
        save(f"F03_ecdf_{variable}.png")

    names = ["pre_carrier_h", "transit_h", "promised_h"]
    matrix = frame[names].corr(method="spearman").to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(3), names, rotation=25)
    ax.set_yticks(range(3), names)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Spearman rho")
    ax.set_title(f"Süreler arası sıra korelasyonu (N={len(frame):,})")
    save("F03_correlation_heatmap.png")
    for row in corr.itertuples():
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hexbin(
            frame[row.variable_x],
            frame[row.variable_y],
            gridsize=55,
            bins="log",
            cmap="Blues",
            mincnt=1,
        )
        ax.set(
            xlabel=f"{row.variable_x} (saat)",
            ylabel=f"{row.variable_y} (saat)",
            title=f"İlişki: rho={row.spearman_rho:.3f}, N={row.paired_n:,}",
        )
        save(f"F03_dependence_{row.variable_x}_{row.variable_y}.png")
    acf_titles = {
        "interarrival_event": ("Geliş süresi / olay sırası", frame.interarrival_h.count()),
        "hourly_calendar": ("Saatlik sipariş sayısı", len(calendars["hourly"])),
        "daily_calendar": ("Günlük sipariş sayısı", len(calendars["daily"])),
    }
    for name, table in acfs.items():
        title, sample_n = acf_titles[name]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.vlines(table.lag, 0, table.acf, color=BLUE)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(
            xlabel="Gecikme (olay indeksi / takvim aralığı)",
            ylabel="ACF",
            title=f"Otokorelasyon: {title} (N={sample_n:,} aralık)",
        )
        save(f"F03_acf_{name}.png")
    for name, table in calendars.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(pd.to_datetime(table.period_start), table["count"], color=ORANGE, linewidth=0.7)
        ax.set(
            xlabel="Takvim zamanı",
            ylabel="Sipariş sayısı / aralık",
            title=f"Eğitim sipariş yoğunluğu: {name} (aralık={len(table):,})",
        )
        save(f"F03_arrival_{name}.png")
    return paths
