"""F10I-M4 quarter/state conditional joint empirical model."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from delivery_sim.improvement import COLS, MODULUS, ROOT, sha256

CONFIG = ROOT / "config/f10i_m4_v1.json"
CUSTOMERS = ROOT / "data/raw/olist_customers_dataset.csv"
ORDERS = ROOT / "data/raw/olist_orders_dataset.csv"
META = ROOT / "data/metadata"
TABLES = ROOT / "outputs/tables"
STATES = frozenset(
    "AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO".split()
)


def config() -> dict:
    """Read the predeclared experiment contract."""
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def customer_map() -> pd.Series:
    """Validate one customer record per key and map missing states to fallback."""
    customers = pd.read_csv(CUSTOMERS, dtype=str, keep_default_na=False)
    if not {"customer_id", "customer_state"}.issubset(customers.columns):
        raise ValueError("Customer columns missing")
    if customers.customer_id.eq("").any() or not customers.customer_id.is_unique:
        raise ValueError("Missing or duplicate customer keys")
    return customers.set_index("customer_id").customer_state


def attach_states(frame: pd.DataFrame, mapping: pd.Series) -> pd.DataFrame:
    """Join by order ID to the raw order's customer ID without multiplying rows."""
    raw = pd.read_csv(ORDERS, usecols=["order_id", "customer_id"], dtype=str)
    if raw.order_id.isna().any() or not raw.order_id.is_unique or not frame.order_id.is_unique:
        raise ValueError("Missing or duplicate order keys")
    keys = raw.set_index("order_id").customer_id
    result = frame.copy()
    result["customer_state"] = result.order_id.map(keys).map(mapping).fillna("UNKNOWN")
    result.loc[~result.customer_state.isin(STATES), "customer_state"] = "UNKNOWN"
    return result


def sample(model: str, pool: pd.DataFrame, query: pd.DataFrame, draws: np.ndarray,
           minimum: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw complete triples using the declared state/quarter fallback hierarchy."""
    if model not in ("M0", "M1", "M4") or pool.empty or len(query) != len(draws):
        raise ValueError("Invalid regional sample arguments")
    if minimum < 1 or np.any((draws <= 0) | (draws >= MODULUS)):
        raise ValueError("Invalid threshold or LCG state")
    values = pool[list(COLS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid historical triple")
    hq = pool.purchase_timestamp.dt.quarter.to_numpy()
    qq = query.purchase_timestamp.dt.quarter.to_numpy()
    hs = pool.customer_state.to_numpy()
    qs = query.customer_state.to_numpy()
    indices = np.empty(len(draws), dtype=np.int64)
    levels = np.empty(len(draws), dtype=object)
    if model == "M0":
        return values[(len(pool) * draws - 1) // MODULUS], np.full(len(draws), "global")
    for quarter in np.unique(qq):
        qmask = qq == quarter
        qpool = np.flatnonzero(hq == quarter)
        if model == "M1":
            candidates = qpool if len(qpool) >= minimum else np.arange(len(pool))
            indices[qmask] = candidates[(len(candidates) * draws[qmask] - 1) // MODULUS]
            levels[qmask] = "quarter" if len(qpool) >= minimum else "global"
            continue
        for state in np.unique(qs[qmask]):
            mask = qmask & (qs == state)
            group = np.flatnonzero((hq == quarter) & (hs == state))
            if state in STATES and len(group) >= minimum:
                candidates, level = group, "quarter_state"
            elif len(qpool) >= minimum:
                candidates, level = qpool, "quarter"
            else:
                candidates, level = np.arange(len(pool)), "global"
            indices[mask] = candidates[(len(candidates) * draws[mask] - 1) // MODULUS]
            levels[mask] = level
    return values[indices], levels


def write_json(path, value):
    """Write deterministic UTF-8 JSON with finite values."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(name, frame):
    """Save stable, portable result tables."""
    frame.to_csv(TABLES / name, index=False, float_format="%.17g", lineterminator="\n")


def source_hashes():
    """Record all inputs and code frozen before external evaluation."""
    paths = [CONFIG, CUSTOMERS, ORDERS, ROOT / "data/processed/orders_train.csv",
             ROOT / "src/delivery_sim/regional_model.py", ROOT / "scripts/run_f10i_m4.py",
             ROOT / "config/f10_improvement_v1.json", ROOT / "src/delivery_sim/improvement.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
