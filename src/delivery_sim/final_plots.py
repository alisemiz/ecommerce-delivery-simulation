"""Academic F10 figures based on exported aggregate tables."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from delivery_sim.final_analysis import SCENARIOS, write_table  # noqa: E402

COLORS = ("#27618c", "#dd8530", "#238578", "#80569b")
LABELS = ("S0 Temel", "S1 Kargo öncesi", "S2 Taşıma", "S3 İkisi")


def distribution_tables(root: Path, simulated, observed) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export full-range histogram counts and exact empirical CDF coordinates."""
    sim, obs = np.sort(np.asarray(simulated)), np.sort(np.asarray(observed))
    edges = np.linspace(min(sim[0], obs[0]), max(sim[-1], obs[-1]), 71)
    hist = pd.DataFrame(
        {
            "left_h": edges[:-1],
            "right_h": edges[1:],
            "sim_count": np.histogram(sim, edges)[0],
            "observed_count": np.histogram(obs, edges)[0],
        }
    )
    x = np.unique(np.concatenate((sim, obs)))
    ecdf = pd.DataFrame(
        {
            "total_h": x,
            "sim_ecdf": np.searchsorted(sim, x, side="right") / len(sim),
            "observed_ecdf": np.searchsorted(obs, x, side="right") / len(obs),
        }
    )
    write_table(root, "F10_validation_histogram.csv", hist)
    write_table(root, "F10_validation_ecdf.csv", ecdf)
    return hist, ecdf


def create_plots(root: Path, summary, ci, paired, validation, hist, ecdf) -> list[Path]:
    """Render all required figures at 220 DPI from F10 table values."""
    folder = root / "outputs/figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 13, "axes.labelsize": 10})

    def save(fig, name):
        fig.tight_layout()
        path = folder / f"F10_{name}.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    def bars(field, title, ylabel, name, scale=1):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            LABELS,
            summary.set_index("scenario_id").loc[list(SCENARIOS), field] * scale,
            color=COLORS,
        )
        ax.set(title=title, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        save(fig, name)

    bars("mean_total_h", "Ortalama teslimat süresi", "Saat", "01_mean_total")
    bars("mean_late_h", "Ortalama gecikme · tüm siparişler", "Saat", "02_mean_late")
    bars("on_time_rate", "Zamanında teslim oranı", "Yüzde", "03_on_time", 100)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(4)
    for offset, field, label, color in (
        (-0.18, "p90_total_h", "P90", COLORS[0]),
        (0.18, "p95_total_h", "P95", COLORS[2]),
    ):
        ax.bar(
            x + offset,
            summary.set_index("scenario_id").loc[list(SCENARIOS), field],
            width=0.36,
            label=label,
            color=color,
        )
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Saat", title="Havuzlanmış teslimat yüzdelikleri")
    ax.legend()
    save(fig, "04_percentiles")

    for metric, title, ylabel, name, scale in (
        ("mean_total_h", "Ortalama teslimat süresi · %95 güven aralığı", "Saat", "05_total_ci", 1),
        ("mean_late_h", "Ortalama gecikme · %95 güven aralığı", "Saat", "06_late_ci", 1),
        ("on_time_rate", "Zamanında teslim · %95 güven aralığı", "Yüzde", "07_on_time_ci", 100),
    ):
        data = ci.loc[ci.metric == metric].set_index("scenario_id").loc[list(SCENARIOS)]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.errorbar(
            x,
            data["mean"] * scale,
            yerr=np.array([data["mean"] - data.ci_lower, data.ci_upper - data["mean"]]) * scale,
            fmt="none",
            ecolor="#334155",
            capsize=5,
        )
        ax.scatter(x, data["mean"] * scale, c=COLORS, s=55, zorder=3)
        ax.set(xticks=x, xticklabels=LABELS, ylabel=ylabel, title=title)
        ax.grid(axis="y", alpha=0.25)
        save(fig, name)

    data = paired.loc[paired.metric == "mean_total_h"].set_index("scenario_id")
    data = data.loc[list(SCENARIOS[1:])]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0, color="#555555", linewidth=1)
    ax.errorbar(
        range(3),
        data.mean_difference,
        yerr=np.array(
            [
                data.mean_difference - data.difference_ci_lower,
                data.difference_ci_upper - data.mean_difference,
            ]
        ),
        fmt="o",
        color=COLORS[0],
        capsize=5,
    )
    ax.set(
        xticks=range(3),
        xticklabels=("S1 − S0", "S2 − S0", "S3 − S0"),
        ylabel="Saat",
        title="Eşleştirilmiş ortalama teslim farkları · %95 GA",
    )
    save(fig, "08_paired")

    fig, ax = plt.subplots(figsize=(7, 4))
    widths = hist.right_h - hist.left_h
    ax.stairs(
        hist.sim_count / hist.sim_count.sum(),
        [*hist.left_h, hist.right_h.iloc[-1]],
        color=COLORS[0],
        label="S0 · 30 tekrar",
    )
    ax.stairs(
        hist.observed_count / hist.observed_count.sum(),
        [*hist.left_h, hist.right_h.iloc[-1]],
        color=COLORS[2],
        label="Ayrılmış veri",
    )
    if not widths.gt(0).all():
        raise ValueError("Invalid histogram widths")
    ax.set(title="Teslimat süresi dağılımı", xlabel="Saat", ylabel="Sınıf oranı")
    ax.legend()
    save(fig, "09_validation_hist")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(ecdf.total_h, ecdf.sim_ecdf, where="post", color=COLORS[0], label="S0 · 30 tekrar")
    ax.step(ecdf.total_h, ecdf.observed_ecdf, where="post", color=COLORS[2], label="Ayrılmış veri")
    ax.set(title="Teslimat süresi ampirik dağılımı", xlabel="Saat", ylabel="Birikimli oran")
    ax.legend()
    inset = ax.inset_axes([0.46, 0.29, 0.47, 0.39])
    inset.step(ecdf.total_h, ecdf.sim_ecdf, where="post", color=COLORS[0])
    inset.step(ecdf.total_h, ecdf.observed_ecdf, where="post", color=COLORS[2])
    inset.set(xlim=(0, 1000), ylim=(0, 1), title="0–1.000 saat ayrıntısı")
    inset.tick_params(labelsize=7)
    inset.title.set_fontsize(8)
    save(fig, "10_validation_ecdf")

    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, field, label, color in (
        (-0.18, "mean_pre_h", "Kargo öncesi", COLORS[0]),
        (0.18, "mean_transit_h", "Taşıma", COLORS[2]),
    ):
        ax.bar(
            x + offset,
            summary.set_index("scenario_id").loc[list(SCENARIOS), field],
            width=0.36,
            label=label,
            color=color,
        )
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Saat", title="Süre bileşenleri")
    ax.legend()
    save(fig, "11_stage_means")
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, field, label, color in (
        (-0.18, "mean_wip", "Ortalama · tekrar ort.", COLORS[0]),
        (0.18, "max_wip", "Tüm koşuların tepesi", COLORS[2]),
    ):
        ax.bar(
            x + offset,
            summary.set_index("scenario_id").loc[list(SCENARIOS), field],
            width=0.36,
            label=label,
            color=color,
        )
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Sipariş", title="WIP karşılaştırması")
    ax.legend()
    save(fig, "12_wip")
    gaps = validation.loc[
        validation.metric.isin(
            [
                "mean_interarrival_h",
                "median_interarrival_h",
                "p90_interarrival_h",
                "p95_interarrival_h",
            ]
        )
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    xg = np.arange(len(gaps))
    ax.bar(xg - 0.18, gaps.simulated, width=0.36, color=COLORS[0], label="S0")
    ax.bar(xg + 0.18, gaps.observed, width=0.36, color=COLORS[2], label="Ayrılmış veri")
    ax.set(
        xticks=xg,
        xticklabels=("Ortalama", "Medyan", "P90", "P95"),
        ylabel="Saat",
        title="Geliş aralığı özellikleri",
    )
    ax.legend()
    save(fig, "13_interarrival")
    return paths
