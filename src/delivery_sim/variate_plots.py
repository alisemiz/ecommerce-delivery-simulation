"""F06 figures comparing verified training atoms with generated base inputs."""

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

from delivery_sim.variate_diagnostics import training_values_from_empirical

BLUE = "#145c8e"
ORANGE = "#d07825"
GREEN = "#31805c"

INPUTS = (
    ("interarrival_h", "sampled_gap_h", "Geliş aralığı", "interarrival_h"),
    ("pre_carrier_h", "pre_base_h", "Kargo öncesi süre", "pre_carrier_h"),
    ("transit_h", "transit_base_h", "Taşıma süresi", "transit_h"),
    ("promised_h", "promised_h", "Vaat süresi", "promised_h"),
)


def _save(fig: plt.Figure, directory: Path, filename: str) -> Path:
    """Write an explicitly sized 220 DPI PNG with deterministic metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, dpi=220, metadata={"Software": "delivery-sim F06"})
    plt.close(fig)
    return path


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the full right-continuous ECDF step coordinates."""
    ordered = np.sort(values)
    return ordered, np.arange(1, len(ordered) + 1) / len(ordered)


def create_plots(
    root: Path,
    empirical_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    inputs_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> list[Path]:
    """Render all F06 marginal, zero, joint, and repetition diagnostics."""
    required = {
        "repeat_id", "order_index", "sampled_gap_h", "gap_h", "pre_base_h",
        "transit_base_h", "promised_h",
    }
    if not required.issubset(inputs_df.columns) or inputs_df.empty:
        raise ValueError("F06 plots need complete generated base input columns.")
    if len(stats_df) < 6 or len(corr_df) != 3:
        raise ValueError("F06 diagnostic tables are incomplete for plotting.")
    out = root / "outputs/figures"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12})
    paths: list[Path] = []
    training = {
        variable: training_values_from_empirical(empirical_df, variable)
        for variable, _, _, _ in INPUTS
    }

    for variable, generated_column, label, stem in INPUTS:
        observed = training[variable]
        generated = inputs_df[generated_column].to_numpy(dtype=float)
        if not np.all(np.isfinite(generated)) or np.any(generated < 0):
            raise ValueError(f"Invalid F06 plot values: {generated_column}.")
        upper = max(float(np.max(observed)), float(np.max(generated)))
        if upper <= 0:
            upper = 1.0
        edges = np.linspace(0, upper, 81)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(
            observed,
            bins=edges,
            density=True,
            histtype="step",
            linewidth=1.7,
            color=BLUE,
            label=f"Eğitim (N={len(observed):,})",
        )
        ax.hist(
            generated,
            bins=edges,
            density=True,
            histtype="step",
            linewidth=1.7,
            color=ORANGE,
            label=f"Üretilen (N={len(generated):,})",
        )
        ax.set(
            title=f"{label}: eğitim ve üretilen histogramı",
            xlabel=f"{label} (saat)",
            ylabel="Histogram yoğunluğu (1/saat)",
            xlim=(0, upper),
        )
        ax.legend()
        ax.grid(alpha=0.15)
        paths.append(_save(fig, out, f"F06_hist_{stem}.png"))

        x_real, y_real = _ecdf(observed)
        x_generated, y_generated = _ecdf(generated)
        distance = float(
            stats_df.loc[
                stats_df["generated_variable"] == generated_column,
                "ecdf_max_absolute_difference",
            ].iloc[0]
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(
            x_real, y_real, drawstyle="steps-post", color=BLUE, linewidth=1.3,
            label=f"Eğitim (N={len(observed):,})",
        )
        ax.plot(
            x_generated, y_generated, drawstyle="steps-post", color=ORANGE,
            linewidth=1.3, label=f"Üretilen (N={len(generated):,})",
        )
        ax.set(
            title=f"{label}: ampirik CDF karşılaştırması (en büyük fark {distance:.4f})",
            xlabel=f"{label} (saat)",
            ylabel="Birikimli olasılık",
            xlim=(0, upper),
            ylim=(0, 1),
        )
        ax.legend()
        ax.grid(alpha=0.15)
        paths.append(_save(fig, out, f"F06_ecdf_{stem}.png"))

    basic = stats_df.loc[
        stats_df["generated_variable"].isin(
            ["sampled_gap_h", "pre_base_h", "transit_base_h", "promised_h"]
        )
    ].copy()
    if len(basic) != 4:
        raise ValueError("F06 zero-rate plot requires four base input rows.")
    labels = ["Geliş", "Kargo öncesi", "Taşıma", "Vaat"]
    x = np.arange(4)
    training_zero = basic["training_zero_rate"].to_numpy(dtype=float) * 100
    generated_zero = basic["generated_zero_rate"].to_numpy(dtype=float) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    left = ax.bar(x - 0.18, training_zero, 0.36, color=BLUE, label="Eğitim")
    right = ax.bar(x + 0.18, generated_zero, 0.36, color=ORANGE, label="Üretilen")
    ax.bar_label(left, fmt="%.3f%%", padding=3, fontsize=8)
    ax.bar_label(right, fmt="%.3f%%", padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set(
        title=f"Sıfır süre oranları: eğitim ve üretilen (N={len(inputs_df):,} temel sipariş)",
        ylabel="Sıfır oranı (%)",
    )
    ax.set_ylim(0, max(0.7, float(np.max([training_zero, generated_zero])) * 1.25))
    ax.legend()
    paths.append(_save(fig, out, "F06_zero_rates.png"))

    pool_columns = ["pre_carrier_h", "transit_h", "promised_h"]
    generated_columns = ["pre_base_h", "transit_base_h", "promised_h"]
    real_corr = pool_df[pool_columns].corr(method="spearman").to_numpy(dtype=float)
    generated_corr = inputs_df[generated_columns].corr(method="spearman").to_numpy(dtype=float)
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharex=True, sharey=True, layout="constrained"
    )
    matrix_labels = ["Kargo öncesi", "Taşıma", "Vaat"]
    for ax, matrix, title in (
        (axes[0], real_corr, f"Eğitim (N={len(pool_df):,})"),
        (axes[1], generated_corr, f"Üretilen (N={len(inputs_df):,})"),
    ):
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(3), matrix_labels, rotation=25, ha="right")
        ax.set_yticks(range(3), matrix_labels)
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    fontsize=9, color="white" if abs(matrix[i, j]) > 0.7 else "black",
                )
    fig.colorbar(im, ax=axes, shrink=0.78, pad=0.035, label="Spearman rho")
    fig.suptitle("Üçlü süre bağımlılığı: Spearman korelasyonları")
    paths.append(_save(fig, out, "F06_spearman_matrices.png"))

    transit_train = pool_df["transit_h"].to_numpy(dtype=float)
    promised_train = pool_df["promised_h"].to_numpy(dtype=float)
    transit_generated = inputs_df["transit_base_h"].to_numpy(dtype=float)
    promised_generated = inputs_df["promised_h"].to_numpy(dtype=float)
    transit_limit = max(float(np.max(transit_train)), float(np.max(transit_generated)))
    promised_limit = max(float(np.max(promised_train)), float(np.max(promised_generated)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, tx, py, title, color in (
        (axes[0], transit_train, promised_train, f"Eğitim (N={len(pool_df):,})", BLUE),
        (
            axes[1], transit_generated, promised_generated,
            f"Üretilen (N={len(inputs_df):,})", ORANGE,
        ),
    ):
        ax.scatter(tx, py, s=3, alpha=0.16, color=color, rasterized=True)
        ax.set(
            title=title,
            xlabel="Taşıma süresi (saat)",
            xlim=(0, transit_limit),
            ylim=(0, promised_limit),
        )
        ax.grid(alpha=0.12)
    axes[0].set_ylabel("Vaat süresi (saat)")
    fig.suptitle("Taşıma–vaat ilişkisi: aynı tarihsel satırdan örnekleme")
    paths.append(_save(fig, out, "F06_transit_promised_dependence.png"))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (variable, generated_column, label, _) in zip(axes.flat, INPUTS, strict=True):
        means = inputs_df.groupby("repeat_id", sort=True)[generated_column].mean()
        reference_mean = float(np.mean(training[variable]))
        ax.plot(means.index.to_numpy(), means.to_numpy(), marker="o", markersize=2.5, color=BLUE)
        ax.axhline(reference_mean, color=ORANGE, linestyle="--", label="Eğitim ortalaması")
        ax.set(
            title=f"{label} (N=1.000/tekrar)",
            ylabel="Ortalama süre (saat)",
            xlim=(0, 29),
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    axes[1, 0].set_xlabel("Tekrar kimliği (0–29)")
    axes[1, 1].set_xlabel("Tekrar kimliği (0–29)")
    fig.suptitle(f"Temel girdi ortalamaları: {inputs_df['repeat_id'].nunique()} tekrar")
    paths.append(_save(fig, out, "F06_repeat_means.png"))

    first = inputs_df.loc[inputs_df["repeat_id"] == 0].sort_values("order_index")
    if len(first) != 1000:
        raise ValueError("F06 first-repeat gap plot requires exactly 1000 orders.")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        first["order_index"], first["sampled_gap_h"], color=BLUE, linewidth=0.9,
        label="Örneklenen geliş aralığı",
    )
    ax.plot(
        first["order_index"], first["gap_h"], color=ORANGE,
        linewidth=0.7, alpha=0.8, label="Uygulanan geliş aralığı",
    )
    ax.set(
        title="İlk tekrarın örneklenen geliş aralıkları (N=1.000)",
        xlabel="Sipariş sırası",
        ylabel="Geliş aralığı (saat)",
        xlim=(1, 1000),
    )
    ax.legend()
    ax.grid(alpha=0.15)
    paths.append(_save(fig, out, "F06_first_repeat_gap_sequence.png"))
    return paths
