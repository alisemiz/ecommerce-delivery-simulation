"""F05 LCG and uniform KS diagnostic figures from computed sequence tables."""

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
GREEN = "#31805c"


def _save(fig, directory: Path, filename: str) -> Path:
    """Save a reproducible, presentation-ready PNG without a time stamp."""
    path = directory / filename
    fig.tight_layout()
    fig.savefig(path, dpi=220, metadata={"Software": "delivery-sim F05"})
    plt.close(fig)
    return path


def create_plots(
    root: Path, sequence_df: pd.DataFrame, ks_df: pd.DataFrame, summary: dict
) -> list[Path]:
    """Create six F05 figures using the original and sorted calculated uniforms."""
    required_sequence = {"index", "uniform"}
    required_ks = {
        "rank",
        "uniform_sorted",
        "empirical_cdf_upper",
        "empirical_cdf_lower",
        "theoretical_cdf",
        "d_plus",
        "d_minus",
    }
    if not required_sequence.issubset(sequence_df) or not required_ks.issubset(ks_df):
        raise ValueError("F05 grafik girdilerinde zorunlu sütun eksik.")
    uniforms = sequence_df["uniform"].to_numpy(dtype=float)
    sorted_uniforms = ks_df["uniform_sorted"].to_numpy(dtype=float)
    n = len(uniforms)
    if n == 0 or len(ks_df) != n or not np.all(np.isfinite(uniforms)):
        raise ValueError("F05 grafik örneklemi geçersiz.")
    if not np.array_equal(np.sort(uniforms), sorted_uniforms):
        raise ValueError("KS sıralı örneklemi LCG dizisinin permütasyonu değil.")
    out = root / "outputs/figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 100})
    paths = []

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        uniforms,
        bins=np.linspace(0, 1, 21),
        density=True,
        color=BLUE,
        alpha=0.78,
        edgecolor="white",
        label="Gözlenen yoğunluk",
    )
    ax.axhline(1, color=ORANGE, linewidth=2, label="Uniform(0,1) teorik yoğunluk")
    ax.set(
        xlabel="Üretilen U değeri",
        ylabel="Olasılık yoğunluğu",
        title=f"LCG uniform histogramı: 20 eşit sınıf (N={n:,})",
        xlim=(0, 1),
    )
    ax.legend()
    paths.append(_save(fig, out, "F05_uniform_histogram.png"))

    upper = ks_df["empirical_cdf_upper"].to_numpy(dtype=float)
    lower = ks_df["empirical_cdf_lower"].to_numpy(dtype=float)
    theoretical = ks_df["theoretical_cdf"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.step(
        np.r_[0, sorted_uniforms, 1],
        np.r_[0, upper, 1],
        where="post",
        color=BLUE,
        linewidth=1.6,
        label="Ampirik basamak ECDF",
    )
    ax.plot([0, 1], [0, 1], color=ORANGE, linewidth=1.5, linestyle="--", label="Teorik F(u)=u")
    ax.set(
        xlabel="U değeri",
        ylabel="Birikimli olasılık",
        title=f"LCG uniform ECDF ve teorik CDF (N={n:,})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    paths.append(_save(fig, out, "F05_uniform_ecdf.png"))

    plus_rank = int(summary["d_plus_rank"])
    minus_rank = int(summary["d_minus_rank"])
    if not (1 <= plus_rank <= n and 1 <= minus_rank <= n):
        raise ValueError("KS maksimum fark sıra indeksleri geçersiz.")
    plus_i, minus_i = plus_rank - 1, minus_rank - 1
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.step(
        np.r_[0, sorted_uniforms, 1],
        np.r_[0, upper, 1],
        where="post",
        color=BLUE,
        linewidth=1.5,
        label="Ampirik basamak ECDF",
    )
    ax.plot([0, 1], [0, 1], color="#555555", linestyle="--", label="Teorik F(u)=u")
    ax.vlines(
        sorted_uniforms[plus_i],
        theoretical[plus_i],
        upper[plus_i],
        color=ORANGE,
        linewidth=3,
        label=f"D+={summary['d_plus']:.6f} (sıra {plus_rank})",
    )
    ax.vlines(
        sorted_uniforms[minus_i],
        lower[minus_i],
        theoretical[minus_i],
        color=GREEN,
        linewidth=3,
        label=f"D−={summary['d_minus']:.6f} (sıra {minus_rank})",
    )
    ax.scatter(
        [sorted_uniforms[plus_i], sorted_uniforms[minus_i]],
        [upper[plus_i], lower[minus_i]],
        color=[ORANGE, GREEN],
        s=45,
        zorder=4,
    )
    ax.set(
        xlabel="Sıralı U değeri",
        ylabel="Birikimli olasılık",
        title=f"KS en büyük farklar: D={summary['d']:.6f} (N={n:,})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(fontsize=9, loc="lower right")
    paths.append(_save(fig, out, "F05_ks_max_difference.png"))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sequence_df["index"].to_numpy(), uniforms, color=BLUE, linewidth=0.75)
    ax.set(
        xlabel="Üretim sırası i",
        ylabel="Uᵢ",
        title=f"LCG üretim sırası boyunca uniform değerler (N={n:,})",
        ylim=(0, 1),
    )
    paths.append(_save(fig, out, "F05_lcg_sequence.png"))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(uniforms[:-1], uniforms[1:], s=11, alpha=0.48, color=BLUE)
    ax.set(
        xlabel="Uᵢ",
        ylabel="Uᵢ₊₁",
        title=f"Ardışık LCG uniform çiftleri (N={n - 1:,} çift)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    paths.append(_save(fig, out, "F05_serial_scatter.png"))

    positions = (np.arange(1, n + 1) - 0.5) / n
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(positions, sorted_uniforms, s=10, alpha=0.65, color=BLUE, label="Gözlenen sıralı U")
    ax.plot([0, 1], [0, 1], linestyle="--", color=ORANGE, label="Referans y=x")
    ax.set(
        xlabel="Uniform teorik yüzdelik (i−0,5)/N",
        ylabel="Gözlenen sıralı U",
        title=f"Uniform Q-Q karşılaştırması (N={n:,})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    paths.append(_save(fig, out, "F05_uniform_qq.png"))
    return paths
