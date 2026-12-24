"""F07 figures from completed SimPy results and real event timestamps."""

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

COLORS = ("#145c8e", "#d07825", "#31805c", "#8b5aa8")


def _save(fig: plt.Figure, root: Path, filename: str) -> Path:
    """Write a deterministic high-resolution PNG."""
    path = root / "outputs/figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, metadata={"Software": "delivery-sim F07"})
    plt.close(fig)
    return path


def _wip_curve(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Take the net WIP after all real events at each fifth-second timestamp."""
    frame = events.copy()
    frame["tick"] = np.rint(frame["time_h"].to_numpy() * 18_000).astype(np.int64)
    grouped = frame.groupby("tick", sort=True)["wip_after"].last()
    x = np.r_[0.0, grouped.index.to_numpy(dtype=float) / 18_000]
    y = np.r_[0, grouped.to_numpy(dtype=int)]
    return x, y


def create_plots(
    root: Path,
    results: pd.DataFrame,
    events: pd.DataFrame,
    kpis: pd.DataFrame,
    summary: pd.DataFrame,
) -> list[Path]:
    """Render ten F07 performance and reference-run event figures."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    paths = []
    scenarios = summary["scenario_id"].tolist()
    for column, label, name in (
        ("mean_total_h_pooled_orders", "Ortalama teslimat süresi (saat)", "mean_total"),
        ("mean_late_h_pooled_orders", "Ortalama gecikme (saat)", "mean_late"),
        ("on_time_rate_pooled_orders", "Zamanında teslimat oranı", "on_time_rate"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        values = summary[column].to_numpy(dtype=float)
        bars = ax.bar(scenarios, values, color=COLORS)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(
            title=f"Dört senaryo: {label.lower()} (30.000 sipariş/senaryo)",
            ylabel=label,
        )
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", alpha=0.15)
        paths.append(_save(fig, root, f"F07_{name}.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.35
    positions = np.arange(4)
    pre = summary["scenario_id"].map(
        results.groupby("scenario_id")["pre_h"].mean()
    ).to_numpy()
    transit = summary["scenario_id"].map(
        results.groupby("scenario_id")["transit_h"].mean()
    ).to_numpy()
    ax.bar(positions - width / 2, pre, width, label="Kargo öncesi", color=COLORS[0])
    ax.bar(positions + width / 2, transit, width, label="Taşıma", color=COLORS[1])
    ax.set_xticks(positions, scenarios)
    ax.set(
        title="Dört senaryo: iki geçen süre (30.000 sipariş/senaryo)",
        ylabel="Ortalama süre (saat)",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    paths.append(_save(fig, root, "F07_stage_means.png"))

    first_events = events.loc[events["repeat_id"] == 0]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    first_curve = first_events.loc[first_events["scenario_id"] == "S0"]
    x, y = _wip_curve(first_curve)
    ax.step(x, y, where="post", color=COLORS[0])
    ax.set(title="Referans tekrar S0: gerçek olaylardan WIP (N=1.000)",
           xlabel="Simülasyon zamanı (saat)", ylabel="Aktif sipariş (WIP)")
    ax.grid(alpha=0.15)
    paths.append(_save(fig, root, "F07_reference_wip.png"))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for scenario, color in zip(scenarios, COLORS, strict=True):
        x, y = _wip_curve(first_events.loc[first_events["scenario_id"] == scenario])
        ax.step(x, y, where="post", label=scenario, alpha=0.8, color=color)
    ax.set(title="Referans tekrar: dört senaryo WIP (N=1.000/senaryo)",
           xlabel="Simülasyon zamanı (saat)", ylabel="Aktif sipariş (WIP)")
    ax.legend()
    ax.grid(alpha=0.15)
    paths.append(_save(fig, root, "F07_scenario_wip.png"))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    log = first_curve.sort_values("time_h", kind="stable")
    for kind, label, color in (
        ("arrival", "Kümülatif giriş", COLORS[0]),
        ("delivery", "Kümülatif teslim", COLORS[1]),
    ):
        times = log.loc[log["event_type"] == kind, "time_h"].to_numpy()
        ax.step(times, np.arange(1, len(times) + 1), where="post",
                label=label, color=color)
    ax.set(title="Referans tekrar S0: giriş ve teslim olayları (N=1.000)",
           xlabel="Simülasyon zamanı (saat)", ylabel="Kümülatif sipariş")
    ax.legend()
    ax.grid(alpha=0.15)
    paths.append(_save(fig, root, "F07_reference_cumulative_events.png"))

    fig, ax = plt.subplots(figsize=(10, 5))
    first_results = results.loc[
        (results["scenario_id"] == "S0") & (results["repeat_id"] == 0)
    ].head(10)
    for pos, row in enumerate(first_results.itertuples(index=False)):
        ax.hlines(pos, row.arrival_h, row.handoff_h, color=COLORS[0], linewidth=5)
        ax.hlines(pos, row.handoff_h, row.delivery_h, color=COLORS[1], linewidth=5)
        ax.plot(row.arrival_h, pos, "o", color=COLORS[2], markersize=4)
    ax.plot([], [], color=COLORS[0], linewidth=5, label="Kargo öncesi")
    ax.plot([], [], color=COLORS[1], linewidth=5, label="Taşıma")
    ax.plot([], [], "o", color=COLORS[2], label="Geliş")
    ax.set_yticks(range(10), first_results["sim_id"].tolist())
    ax.invert_yaxis()
    ax.set(title="Referans tekrar S0: ilk 10 siparişin olay zaman çizelgesi",
           xlabel="Simülasyon zamanı (saat)", ylabel="Sipariş")
    ax.legend()
    ax.grid(axis="x", alpha=0.15)
    paths.append(_save(fig, root, "F07_first_orders_timeline.png"))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    maximum = float(results["total_h"].max())
    edges = np.linspace(0, maximum, 100)
    for scenario, color in zip(scenarios, COLORS, strict=True):
        values = results.loc[results["scenario_id"] == scenario, "total_h"]
        ax.hist(values, bins=edges, histtype="step", density=True,
                label=f"{scenario} (N={len(values):,})", color=color)
    ax.set(title="Dört senaryo: teslimat süresi dağılımı",
           xlabel="Sipariş toplam süresi (saat)", ylabel="Yoğunluk (1/saat)")
    ax.legend()
    ax.grid(alpha=0.15)
    paths.append(_save(fig, root, "F07_total_hist.png"))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for scenario, color in zip(scenarios, COLORS, strict=True):
        ordered = np.sort(
            results.loc[results["scenario_id"] == scenario, "total_h"].to_numpy()
        )
        ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered),
                where="post", label=f"{scenario} (N={len(ordered):,})", color=color)
    ax.set(title="Dört senaryo: teslimat süresi ampirik CDF",
           xlabel="Sipariş toplam süresi (saat)", ylabel="Birikimli olasılık")
    ax.legend()
    ax.grid(alpha=0.15)
    paths.append(_save(fig, root, "F07_total_ecdf.png"))
    return paths
