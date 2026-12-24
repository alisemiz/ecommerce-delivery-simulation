"""Run a three-order synthetic example using the real SimPy engine."""
from pathlib import Path

import pandas as pd

from delivery_sim.simulation import replication_kpis, run_replication

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Print a baseline summary for synthetic orders only."""
    orders = pd.read_csv(ROOT / "tests/fixtures/F07_synthetic_three_orders.csv")
    results, events, wip = run_replication(
        orders, "S0", {"pre_factor": 1.0, "transit_factor": 1.0}
    )
    kpis = replication_kpis(results, wip)
    print(f"Sentetik sipariş: {len(results)}; olay: {len(events)}")
    print(f"Ortalama teslim: {kpis['mean_total_h']:.3f} saat")


if __name__ == "__main__":
    main()
