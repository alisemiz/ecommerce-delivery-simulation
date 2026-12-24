"""Plot the published F10I-M4 aggregate results and a portfolio poster."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Render figures only from the included aggregate scenario table."""
    with (ROOT / "examples/results/F10I_scenario_summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    labels = [r["scenario_id"] for r in rows]
    hours = [float(r["mean_total_h"]) for r in rows]
    colors = ["#315b73", "#427d91", "#16867f", "#04675e"]
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, hours, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(title="Senaryolara göre ortalama teslim süresi", ylabel="Saat", ylim=(0, 310))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "scenarios.png", dpi=160, metadata={"Software": "delivery-sim"})
    plt.close(fig)
    fig = plt.figure(figsize=(9, 11.25), facecolor="#102e3a")
    fig.text(.08, .96, "AKADEMİK PORTFÖY  /  SİMÜLASYON", color="#6bd0bd", fontsize=14, va="top")
    fig.text(.08, .91, "Ürün Teslimat\nSimülasyonu", color="white", fontsize=35,
             fontweight="bold", linespacing=1.1, va="top")
    fig.text(.08, .73, "Olist verisi · Python / SimPy · F10I-M4",
             color="#b9d1d6", fontsize=15, va="top")
    fig.text(.08, .67, "Dört varsayımsal senaryo", color="white",
             fontsize=19, fontweight="bold", va="top")
    ax = fig.add_axes([.14, .34, .76, .27], facecolor="#102e3a")
    bars = ax.barh(labels[::-1], hours[::-1], color=colors[::-1])
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in hours[::-1]],
                 padding=6, color="white", fontsize=12)
    ax.set_xlim(0, 310)
    ax.set_xlabel("Ortalama teslim süresi (saat)", color="#b9d1d6")
    ax.tick_params(colors="white", length=0, labelsize=13)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.08, .24, "52,68 saat", color="#6bd0bd", fontsize=27, fontweight="bold")
    fig.text(.08, .20, "S0 ile S3 farkı, iki sürede %20 azaltım varsayımına dayanır.",
             color="white", fontsize=12)
    fig.text(.08, .15, "Dış doğrulama: ortalama ve P90 hedefleri karşılanmadı.",
             color="#b9d1d6", fontsize=12)
    fig.text(.08, .08, "Ali Semiz  ·  Sakarya Üniversitesi", color="white", fontsize=13)
    fig.text(.08, .045, "Kaynak: Olist v2, CC BY-NC-SA 4.0 · F10I-M4-v1",
             color="#b9d1d6", fontsize=10)
    fig.savefig(folder / "portfolio-poster.png", dpi=140, facecolor=fig.get_facecolor(),
                metadata={"Software": "delivery-sim"})
    plt.close(fig)


if __name__ == "__main__":
    main()
