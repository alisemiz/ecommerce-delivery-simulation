"""F04 distribution and goodness-of-fit figures from the training partition."""

from __future__ import annotations

import json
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
from scipy import stats

VARIABLES = ("interarrival_h", "pre_carrier_h", "transit_h", "promised_h")
CANDIDATES = ("exponential", "gamma", "lognormal", "weibull", "normal")
LABELS = {
    "interarrival_h": "Siparişler arası geliş",
    "pre_carrier_h": "Sipariş–kargo devri",
    "transit_h": "Kargodan teslimata",
    "promised_h": "Vaat edilen süre",
    "exponential": "Üstel",
    "gamma": "Gamma",
    "lognormal": "Lognormal",
    "weibull": "Weibull",
    "normal": "Normal (karşılaştırma)",
}
COLORS = {
    "exponential": "#c04d31",
    "gamma": "#286f9b",
    "lognormal": "#6650a5",
    "weibull": "#31805c",
    "normal": "#a86f12",
}


def _params(row: pd.Series) -> dict:
    """Decode the parameter object stored in distribution_fits.csv."""
    raw = row["parameters"]
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def _frozen(row: pd.Series):
    """Reconstruct a SciPy frozen distribution with explicit parameter conventions."""
    p = _params(row)
    family = row["candidate"]
    if family == "exponential":
        return stats.expon(loc=0, scale=p["scale"])
    if family == "gamma":
        return stats.gamma(a=p["shape"], loc=0, scale=p["scale"])
    if family == "lognormal":
        return stats.lognorm(s=p["sigma"], loc=0, scale=p["scale"])
    if family == "weibull":
        return stats.weibull_min(c=p["shape"], loc=0, scale=p["scale"])
    if family == "normal":
        return stats.norm(loc=p["mu"], scale=p["sigma"])
    raise ValueError(f"Bilinmeyen F04 dağılımı: {family}")


def _p0(row: pd.Series) -> float:
    """Normal comparison is a continuous model, never a fitted point mass."""
    return 0.0 if row["candidate"] == "normal" else float(row["p0"])


def _model_pdf(row: pd.Series, x: np.ndarray) -> np.ndarray:
    model = _frozen(row)
    result = (1 - _p0(row)) * model.pdf(x)
    return np.where(x > 0, result, 0.0) if row["candidate"] != "normal" else result


def _model_cdf(row: pd.Series, x: np.ndarray) -> np.ndarray:
    model = _frozen(row)
    if row["candidate"] == "normal":
        return model.cdf(x)
    p0 = _p0(row)
    return np.where(x < 0, 0, np.where(x == 0, p0, p0 + (1 - p0) * model.cdf(x)))


def _model_ppf(row: pd.Series, probabilities: np.ndarray) -> np.ndarray:
    model = _frozen(row)
    if row["candidate"] == "normal":
        return model.ppf(probabilities)
    p0 = _p0(row)
    conditional = np.clip((probabilities - p0) / (1 - p0), 1e-12, 1 - 1e-12)
    return np.where(probabilities <= p0, 0, model.ppf(conditional))


def _save(out: Path, name: str) -> Path:
    """Save a reproducible presentation-sized PNG with no time metadata."""
    path = out / name
    plt.tight_layout()
    plt.savefig(path, dpi=220, metadata={"Software": "delivery-sim F04"})
    plt.close()
    return path


def _plot_pdf(out: Path, variable: str, values: np.ndarray, fitted: pd.DataFrame) -> list[Path]:
    """Overlay all successful candidate densities on full and P99 empirical views."""
    paths = []
    for mode in ("full", "p99"):
        upper = float(np.max(values) if mode == "full" else np.percentile(values, 99))
        visible = values[(values > 0) & (values <= upper)]
        omitted = int(np.count_nonzero(values > upper))
        edges = np.linspace(0, upper, 81)
        counts, _ = np.histogram(visible, bins=edges)
        density = counts / (len(values) * np.diff(edges))
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.bar(
            edges[:-1],
            density,
            width=np.diff(edges),
            align="edge",
            color="#aebdca",
            alpha=0.6,
            label="Gözlenen pozitif yoğunluk",
        )
        for _, row in fitted.iterrows():
            low = 0.0
            if row.candidate == "normal":
                p = _params(row)
                low = min(0.0, float(p["mu"] - 3 * p["sigma"]))
            grid = np.linspace(low, upper, 700)
            if row.candidate != "normal":
                grid[0] = max(grid[1], np.finfo(float).eps)
            ax.plot(
                grid,
                _model_pdf(row, grid),
                color=COLORS[row.candidate],
                linewidth=1.5,
                label=LABELS[row.candidate],
            )
        zero = int(np.count_nonzero(values == 0))
        ax.text(
            0.98,
            0.95,
            f"Sıfır atomu: {zero:,}/{len(values):,}\nP99 dışı: {omitted:,}",
            ha="right",
            va="top",
            transform=ax.transAxes,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#ddd"},
        )
        view_label = "tam aralık" if mode == "full" else "P99 yakın görünüm"
        ax.set(
            title=f"{LABELS[variable]}: PDF karşılaştırması, {view_label} (N={len(values):,})",
            xlabel="Süre (saat)",
            ylabel="Olasılık yoğunluğu (1/saat)",
            xlim=(0, upper),
        )
        ax.legend(fontsize=8, ncol=2)
        paths.append(_save(out, f"F04_pdf_{variable}_{mode}.png"))
    return paths


def _plot_cdf(out: Path, variable: str, values: np.ndarray, fitted: pd.DataFrame) -> Path:
    """Show the empirical step and every candidate theoretical CDF."""
    unique, freq = np.unique(values, return_counts=True)
    empirical = np.cumsum(freq) / len(values)
    grid = np.linspace(0, float(np.max(values)), 1000)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.step(
        unique, empirical, where="post", color="black", linewidth=1.5, label="Ampirik basamak CDF"
    )
    for _, row in fitted.iterrows():
        ax.plot(
            grid,
            _model_cdf(row, grid),
            color=COLORS[row.candidate],
            linewidth=1.3,
            label=LABELS[row.candidate],
        )
    zero = int(np.count_nonzero(values == 0))
    ax.set(
        title=f"{LABELS[variable]}: ampirik ve teorik CDF (N={len(values):,}; sıfır={zero:,})",
        xlabel="Süre (saat)",
        ylabel="Birikimli olasılık",
        ylim=(0, 1.01),
    )
    ax.legend(fontsize=8, loc="lower right")
    return _save(out, f"F04_cdf_{variable}.png")


def _plot_qq(out: Path, variable: str, values: np.ndarray, fitted: pd.DataFrame) -> Path:
    """Compare full-mixture quantiles away from exact 0 and 1 probabilities."""
    probabilities = np.linspace(0.005, 0.995, 151)
    empirical = np.quantile(values, probabilities, method="linear")
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (_, row) in zip(axs.flat, fitted.iterrows(), strict=False):
        expected = _model_ppf(row, probabilities)
        finite = np.isfinite(expected)
        ax.scatter(expected[finite], empirical[finite], s=7, color=COLORS[row.candidate])
        limit = max(float(np.max(expected[finite])), float(np.max(empirical)))
        ax.plot([0, limit], [0, limit], color="#555", linestyle="--", linewidth=1)
        ax.set(
            title=LABELS[row.candidate], xlabel="Teorik süre (saat)", ylabel="Gözlenen süre (saat)"
        )
    for ax in axs.flat[len(fitted) :]:
        ax.axis("off")
    fig.suptitle(f"{LABELS[variable]}: Q-Q, tam örneklem (N={len(values):,})")
    return _save(out, f"F04_qq_{variable}.png")


def _plot_chi(
    out: Path, variable: str, bins: pd.DataFrame, summary: pd.DataFrame, contribution: bool
) -> Path:
    """Retain all tested candidates in observed/expected and contribution panels."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, candidate in zip(axs.flat, CANDIDATES, strict=False):
        subset = bins.loc[(bins.variable == variable) & (bins.candidate == candidate)]
        result = summary.loc[(summary.variable == variable) & (summary.candidate == candidate)]
        if subset.empty:
            ax.text(0.5, 0.5, "Uygulanamaz / fit başarısız", ha="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        x = np.arange(len(subset))
        if contribution:
            ax.bar(x, subset.chi_square_contribution, color=COLORS[candidate])
            ax.set_ylabel("Ki-kare katkısı")
        else:
            ax.bar(x - 0.19, subset.observed_count, width=0.38, color="#596b7a", label="Gözlenen")
            ax.bar(
                x + 0.19,
                subset.expected_count,
                width=0.38,
                color=COLORS[candidate],
                label="Beklenen",
            )
            ax.set_ylabel("Sipariş sayısı")
            ax.legend(fontsize=7)
        decisions = {
            "REJECTED": "Reddedildi",
            "NOT_REJECTED": "Reddedilemedi",
            "NOT_APPLICABLE": "Uygulanamaz",
        }
        decision = (
            decisions.get(result.decision.iloc[0], "bilinmiyor")
            if not result.empty
            else "bilinmiyor"
        )
        ax.set(title=f"{LABELS[candidate]} — {decision}", xlabel="Nihai sınıf numarası")
    for ax in axs.flat[len(CANDIDATES) :]:
        ax.axis("off")
    label = "sınıf katkıları" if contribution else "gözlenen / beklenen frekanslar"
    fig.suptitle(f"{LABELS[variable]}: Ki-kare {label}")
    suffix = "contributions" if contribution else "observed_expected"
    return _save(out, f"F04_chi_square_{variable}_{suffix}.png")


def _plot_aic(out: Path, fits: pd.DataFrame) -> Path:
    """Compare ΔAIC only inside each variable's comparable likelihood group."""
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, variable in zip(axs.flat, VARIABLES, strict=True):
        subset = fits.loc[(fits.variable == variable) & (fits.fit_status == "SUCCESS")].copy()
        if subset.empty:
            ax.text(0.5, 0.5, "Karşılaştırılabilir aday yok", ha="center", transform=ax.transAxes)
            continue
        group = "full_mixed" if variable in {"interarrival_h", "transit_h"} else "full_continuous"
        subset = subset.loc[subset.comparison_group == group]
        delta = subset.aic.to_numpy() - subset.aic.min()
        ax.bar(
            [LABELS[name] for name in subset.candidate],
            delta,
            color=[COLORS[name] for name in subset.candidate],
        )
        ax.set(
            title=f"{LABELS[variable]} (N={int(subset.n.iloc[0]):,})",
            ylabel="ΔAIC (aynı likelihood grubu)",
        )
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Parametrik adayların karşılaştırılabilir AIC farkları")
    return _save(out, "F04_aic_comparison.png")


def _plot_quantile_errors(out: Path, frame: pd.DataFrame, fits: pd.DataFrame) -> Path:
    """Show P50/P90/P95/P99 errors for all successful fitted candidates."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    probabilities = np.array([0.5, 0.9, 0.95, 0.99])
    for ax, variable in zip(axs.flat, VARIABLES, strict=True):
        observed = np.quantile(frame[variable].dropna(), probabilities)
        subset = fits.loc[(fits.variable == variable) & (fits.fit_status == "SUCCESS")]
        for _, row in subset.iterrows():
            predicted = _model_ppf(row, probabilities)
            relative = 100 * (predicted - observed) / observed
            ax.plot(
                [50, 90, 95, 99],
                relative,
                marker="o",
                markersize=3,
                color=COLORS[row.candidate],
                label=LABELS[row.candidate],
            )
        ax.axhline(0, color="#555", linewidth=0.8)
        ax.set(title=LABELS[variable], xlabel="Yüzdelik", ylabel="Bağıl hata (%)")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Teorik yüzdeliklerin eğitim gözlemlerine göre hatası")
    return _save(out, "F04_quantile_errors.png")


def _plot_selected(out: Path, config: dict) -> Path:
    """Render the selected input-model contract without order identifiers."""
    selected = config.get("selected_input_models", {})
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    rows = []
    for variable in VARIABLES:
        value = selected.get(variable, {})
        if isinstance(value, dict):
            model = value.get("model", "—")
        else:
            model = str(value)
        rows.append(
            [
                LABELS[variable],
                {"empirical": "Ampirik", "joint_empirical": "Ortak ampirik satır"}.get(
                    model, str(model)
                ),
            ]
        )
    table = ax.table(
        cellText=rows,
        colLabels=["Girdi", "Seçilen model"],
        cellLoc="left",
        loc="center",
        colWidths=[0.4, 0.5],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title("F04 nihai simülasyon girdi modelleri (eğitim verisi)")
    return _save(out, "F04_selected_models.png")


def create_plots(
    root: Path,
    frame: pd.DataFrame,
    fits_df: pd.DataFrame,
    bins_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    quantile_df: pd.DataFrame,
    config: dict,
) -> list[Path]:
    """Write F04 figures; no F03 output or input file is modified.

    `quantile_df` is part of the shared F04 interface; the plotted values are
    independently recomputed from fitted parameters and the training frame.
    """
    del quantile_df
    out = root / "outputs/figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "figure.dpi": 100})
    paths: list[Path] = []
    for variable in VARIABLES:
        values = frame[variable].dropna().to_numpy(dtype=float)
        fitted = fits_df.loc[(fits_df.variable == variable) & (fits_df.fit_status == "SUCCESS")]
        fitted = (
            fitted.set_index("candidate")
            .reindex(CANDIDATES)
            .dropna(subset=["parameters"])
            .reset_index()
        )
        if fitted.empty:
            raise ValueError(f"{variable} için grafik çizilecek başarılı aday yok.")
        paths.extend(_plot_pdf(out, variable, values, fitted))
        paths.append(_plot_cdf(out, variable, values, fitted))
        paths.append(_plot_qq(out, variable, values, fitted))
        paths.append(_plot_chi(out, variable, bins_df, summary_df, contribution=False))
        paths.append(_plot_chi(out, variable, bins_df, summary_df, contribution=True))
    paths.append(_plot_aic(out, fits_df))
    paths.append(_plot_quantile_errors(out, frame, fits_df))
    paths.append(_plot_selected(out, config))
    return paths
