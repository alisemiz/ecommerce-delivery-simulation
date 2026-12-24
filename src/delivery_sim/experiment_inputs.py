"""F06 empirical variates and shared, scenario-neutral simulation input contract."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from delivery_sim.rng import LCG, A, C, M, repeat_block_plan
from delivery_sim.rng_outputs import validate_rng_config
from delivery_sim.statistical_analysis import sha256, write_csv, write_json
from delivery_sim.variate_generation import (
    EmpiricalDistribution,
    rank_from_state,
    rank_from_uniform,
    select_joint_row,
    validate_joint_pool,
)

SPEC_HASH = "685c4eb5137aa878d6ea2c9fe4786e3acdf9e28c20ce02af18ae7f11dcc6c4de"
RNG_HASH = "92c866ae22cfb0719686e6914f8e62753d6eb8795d76afa1fa8fb8358a69ae5e"
TRAIN_HASH = "18f2b3d03df13eccea308fb4d581bfeac0c3e2adb051ecf703e57061b8bd18a4"
EMPIRICAL_HASH = "e0a04564aa62da8f1a36dd8908b351b53cedd2830a1fcdb86dc6d76db78d6736"
JOINT_HASH = "8f580b4b5772a44a4f455303c2720830fc657de7ba19f680cff2a60e88d906c0"
FIRST_EIGHT = (16807, 282475249, 1622650073, 984943658,
               1144108930, 470211272, 101027544, 1457850878)
BLOCK_REFERENCES = {
    0: (1, 16807, 221735936),
    1: (221735936, 831748807, 384653807),
    29: (1990671466, 1567592449, 1988301851),
}
FIXED_UNIFORMS = (0.01, 0.25, 0.5, 0.75, 0.99)
EXPECTED_MODELS = {
    "interarrival_h": "empirical",
    "pre_carrier_h": "joint_empirical",
    "transit_h": "joint_empirical",
    "promised_h": "joint_empirical",
}
EXPECTED_SCENARIOS = {
    "S0": {"pre_factor": 1.0, "transit_factor": 1.0},
    "S1": {"pre_factor": 0.8, "transit_factor": 1.0},
    "S2": {"pre_factor": 1.0, "transit_factor": 0.8},
    "S3": {"pre_factor": 0.8, "transit_factor": 0.8},
}
INPUT_COLUMNS = (
    "repeat_id", "order_index", "sim_id", "repeat_start_state", "rng_index_arrival",
    "rng_index_pre", "rng_index_transit", "rng_index_promised", "state_arrival",
    "state_pre", "state_transit", "state_promised", "u_arrival", "u_pre",
    "u_transit", "u_promised", "arrival_rank", "joint_row_index_1_based",
    "sampled_gap_h", "arrival_uniform_applied", "gap_h", "arrival_h", "pre_base_h",
    "transit_base_h", "promised_h",
)


def _read_json(path: Path) -> dict:
    """Read a required UTF-8 object without accepting malformed metadata."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Required JSON cannot be read: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Required JSON must be an object: {path}.")
    return value


def _verify_manifest(root: Path, name: str) -> int:
    """Check actual byte size and SHA-256 of every prior manifested file."""
    manifest = _read_json(root / "data/metadata" / name)
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Prior manifest has no files: {name}.")
    root_resolved = root.resolve()
    for entry in entries:
        relative = entry["relative_path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root_resolved) or not path.is_file():
            raise ValueError(f"Missing/invalid prior file in {name}: {relative}.")
        size = entry.get("size_bytes", entry.get("file_size_bytes"))
        if path.stat().st_size != size or sha256(path) != entry["sha256"]:
            raise ValueError(f"Prior file integrity mismatch in {name}: {relative}.")
    return len(entries)


def verify_prerequisites(root: Path) -> dict:
    """Verify F02–F05 manifests and freeze the selected F04/F05 input contract."""
    expected = {
        "docs/TECHNICAL_SPEC.md": SPEC_HASH,
        "config/rng.json": RNG_HASH,
        "data/processed/orders_train.csv": TRAIN_HASH,
        "outputs/tables/F04_empirical_cdf.csv": EMPIRICAL_HASH,
        "data/processed/F04_joint_service_pool.csv": JOINT_HASH,
    }
    for relative, digest in expected.items():
        if sha256(root / relative) != digest:
            raise ValueError(f"F06 prerequisite SHA-256 mismatch: {relative}.")
    counts = {}
    for name in (
        "processed_manifest.json", "F03_analysis_manifest.json",
        "F04_analysis_manifest.json", "F05_rng_manifest.json",
    ):
        counts[name] = _verify_manifest(root, name)
    model = _read_json(root / "config/model.json")
    distributions = _read_json(root / "config/distributions.json")
    f04_summary = _read_json(root / "data/metadata/F04_distribution_summary.json")
    f05_summary = _read_json(root / "data/metadata/F05_ks_summary.json")
    validate_rng_config(root)
    if model.get("time_unit") != "hours" or model.get("lcg") != {
        "a": A, "c": C, "m": M, "seed": 1
    }:
        raise ValueError("F06 model configuration differs from F05.")
    if (model.get("orders_per_replication"), model.get("repetitions")) != (1000, 30):
        raise ValueError("F06 order/repetition count differs from model configuration.")
    if model.get("scenarios") != EXPECTED_SCENARIOS:
        raise ValueError("F06 scenario factors differ from the technical specification.")
    selected = distributions.get("selected_input_models", {})
    actual_models = {key: selected.get(key, {}).get("model") for key in EXPECTED_MODELS}
    summary_models = {
        item["variable"]: item["selected_model"] for item in f04_summary["selected_models"]
    }
    if actual_models != EXPECTED_MODELS or summary_models != EXPECTED_MODELS:
        raise ValueError("F04 selected empirical input model changed unexpectedly.")
    consumption = distributions.get("random_input_consumption_contract", {})
    if consumption.get("order") != [
        "U_arrival", "U_pre_carrier", "U_transit", "U_promised"
    ] or consumption.get("uniforms_per_order") != 4:
        raise ValueError("F04 four-uniform consumption contract changed unexpectedly.")
    if f05_summary.get("seed") != 1 or f05_summary.get("thousandth_state") != 522329230:
        raise ValueError("F05 RNG summary differs from the prerequisite reference.")
    return {
        "verified_manifest_files": counts,
        "sha256": {relative: sha256(root / relative) for relative in expected},
        "model_config_sha256": sha256(root / "config/model.json"),
        "distribution_config_sha256": sha256(root / "config/distributions.json"),
    }


def build_inputs(
    arrival: EmpiricalDistribution,
    pool: pd.DataFrame,
    *,
    seed: int = 1,
    orders: int = 1000,
    repetitions: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Consume four exact Park–Miller states per order in contiguous blocks."""
    validated_pool = validate_joint_pool(pool)
    plan = repeat_block_plan(seed=seed, orders=orders, repetitions=repetitions)
    continuous = LCG(seed=seed)
    used_states: set[int] = set()
    rows = []
    double_rank_mismatches = 0
    for block in plan.itertuples(index=False):
        generator = LCG(seed=int(block.start_state))
        arrival_h = 0.0
        for order_index in range(1, orders + 1):
            states = tuple(generator.next_state() for _ in range(4))
            for state in states:
                if continuous.next_state() != state:
                    raise ArithmeticError("Blocked LCG stream differs from continuous generation.")
                if state in used_states:
                    raise ArithmeticError("Repeated LCG state in experiment stream.")
                used_states.add(state)
            arrival_rank, sampled_gap = arrival.select_state(states[0], M)
            joint_rank = rank_from_state(len(validated_pool), states[1], M)
            pre_h, transit_h, promised_h = select_joint_row(validated_pool, joint_rank)
            uniforms = tuple(state / M for state in states)
            if rank_from_uniform(arrival.n, uniforms[0]) != arrival_rank:
                double_rank_mismatches += 1
            if rank_from_uniform(len(validated_pool), uniforms[1]) != joint_rank:
                double_rank_mismatches += 1
            applied = order_index > 1
            gap_h = sampled_gap if applied else 0.0
            arrival_h += gap_h
            first_global_index = block.first_consumed_index + 4 * (order_index - 1)
            rows.append(
                (
                    int(block.repetition_id), order_index,
                    f"R{block.repetition_id:02d}-O{order_index:04d}",
                    int(block.start_state),
                    first_global_index, first_global_index + 1,
                    first_global_index + 2, first_global_index + 3,
                    *states, *uniforms, arrival_rank, joint_rank, sampled_gap,
                    applied, gap_h, arrival_h, pre_h, transit_h, promised_h,
                )
            )
        if generator.state != block.end_state:
            raise ArithmeticError(f"Replication {block.repetition_id} final state mismatch.")
    frame = pd.DataFrame.from_records(rows, columns=INPUT_COLUMNS)
    if continuous.index != 4 * orders * repetitions:
        raise ArithmeticError("Continuous LCG verification consumed wrong draw count.")
    return frame, plan, {
        "total_uniforms": continuous.index,
        "distinct_states": len(used_states),
        "first_state": int(frame.iloc[0]["state_arrival"]),
        "last_state": continuous.state,
        "double_rank_mismatches": double_rank_mismatches,
        "blocked_equals_continuous": True,
    }


def fixed_uniform_examples(
    arrival: EmpiricalDistribution, pool: pd.DataFrame
) -> pd.DataFrame:
    """Show real F04 durations selected by five independent fixed U values."""
    rows = []
    for u in FIXED_UNIFORMS:
        arrival_rank, sampled_gap = arrival.select_uniform(u)
        joint_rank = rank_from_uniform(len(pool), u)
        pre_h, transit_h, promised_h = select_joint_row(pool, joint_rank)
        rows.append({
            "uniform": u,
            "arrival_n_times_u": arrival.n * u,
            "arrival_rank": arrival_rank,
            "sampled_gap_h": sampled_gap,
            "joint_n_times_u": len(pool) * u,
            "joint_row_index_1_based": joint_rank,
            "pre_base_h": pre_h,
            "transit_base_h": transit_h,
            "promised_h": promised_h,
            "method": "step_empirical_inverse_and_joint_row",
        })
    return pd.DataFrame.from_records(rows)


def check_references(
    inputs: pd.DataFrame, plan: pd.DataFrame, fixed: pd.DataFrame, stream: dict
) -> dict:
    """Compare computed states, ranks and zero atoms with supplied references."""
    first_eight = tuple(
        int(value)
        for value in inputs.iloc[:2][
            ["state_arrival", "state_pre", "state_transit", "state_promised"]
        ].to_numpy().ravel()
    )
    if first_eight != FIRST_EIGHT:
        raise ArithmeticError("First two orders differ from independent LCG states.")
    checked_blocks = {}
    for repetition, expected in BLOCK_REFERENCES.items():
        block = plan.iloc[repetition]
        actual = (
            int(block["start_state"]), int(block["first_consumed_state"]),
            int(block["end_state"]),
        )
        if actual != expected:
            raise ArithmeticError(f"Replication {repetition} state vector mismatch.")
        checked_blocks[str(repetition)] = {"computed": actual, "reference": expected}
    if stream["last_state"] != 1988301851 or stream["distinct_states"] != 120000:
        raise ArithmeticError("Final or unique experiment LCG state count mismatch.")
    if tuple(int(value) for value in inputs.iloc[:2]["arrival_rank"]) != (1, 40605):
        raise ArithmeticError("First two empirical arrival ranks differ from references.")
    if tuple(int(value) for value in inputs.iloc[:2]["joint_row_index_1_based"]) != (
        10026, 16688
    ):
        raise ArithmeticError("First two joint row indices differ from references.")
    expected_arrival_ranks = (763, 19054, 38107, 57161, 75452)
    expected_joint_ranks = (763, 19054, 38108, 57162, 75453)
    if tuple(fixed["arrival_rank"]) != expected_arrival_ranks:
        raise ArithmeticError("Fixed-U arrival rank references disagree.")
    if tuple(fixed["joint_row_index_1_based"]) != expected_joint_ranks:
        raise ArithmeticError("Fixed-U joint row rank references disagree.")
    sampled_zero = int((inputs["sampled_gap_h"] == 0).sum())
    first_sampled_zero = int(
        ((inputs["order_index"] == 1) & (inputs["sampled_gap_h"] == 0)).sum()
    )
    applicable_zero = int(
        ((inputs["order_index"] > 1) & (inputs["sampled_gap_h"] == 0)).sum()
    )
    applied_zero = int((inputs["gap_h"] == 0).sum())
    if (sampled_zero, first_sampled_zero, applicable_zero, applied_zero) != (
        155, 1, 154, 184
    ):
        raise ArithmeticError("LCG/empirical zero-arrival reference counts disagree.")
    return {
        "first_eight_states": list(first_eight),
        "checked_blocks": checked_blocks,
        "last_state": stream["last_state"],
        "distinct_states": stream["distinct_states"],
        "first_two_arrival_ranks": inputs.iloc[:2]["arrival_rank"].tolist(),
        "first_two_joint_ranks": inputs.iloc[:2]["joint_row_index_1_based"].tolist(),
        "fixed_arrival_ranks": fixed["arrival_rank"].tolist(),
        "fixed_joint_ranks": fixed["joint_row_index_1_based"].tolist(),
        "sampled_zero_count": sampled_zero,
        "first_order_sampled_zero_count": first_sampled_zero,
        "applicable_sampled_zero_count": applicable_zero,
        "applied_zero_count": applied_zero,
    }


def validate_inputs(
    inputs: pd.DataFrame,
    pool: pd.DataFrame,
    arrival_n: int,
    *,
    seed: int = 1,
    orders: int = 1000,
    repetitions: int = 30,
) -> dict[str, int]:
    """Count mathematical violations over every generated order and LCG state."""
    n = orders * repetitions
    state_columns = ["state_arrival", "state_pre", "state_transit", "state_promised"]
    uniform_columns = ["u_arrival", "u_pre", "u_transit", "u_promised"]
    index_columns = [
        "rng_index_arrival", "rng_index_pre", "rng_index_transit", "rng_index_promised"
    ]
    states = inputs[state_columns].to_numpy(dtype=np.int64).ravel()
    uniforms = inputs[uniform_columns].to_numpy(dtype=float).ravel()
    global_indices = inputs[index_columns].to_numpy(dtype=np.int64).ravel()
    expected_states = (A * np.r_[seed, states[:-1]]) % M
    expected_arrival = (arrival_n * inputs["state_arrival"].to_numpy(dtype=np.int64) + M - 1) // M
    expected_joint = (len(pool) * inputs["state_pre"].to_numpy(dtype=np.int64) + M - 1) // M
    joint_ranks = inputs["joint_row_index_1_based"].to_numpy(dtype=np.int64)
    joint_expected = pool.iloc[joint_ranks - 1][
        ["pre_carrier_h", "transit_h", "promised_h"]
    ].to_numpy(dtype=float)
    joint_actual = inputs[["pre_base_h", "transit_base_h", "promised_h"]].to_numpy(dtype=float)
    first = inputs["order_index"].to_numpy(dtype=np.int64) == 1
    gaps = inputs["gap_h"].to_numpy(dtype=float)
    sampled = inputs["sampled_gap_h"].to_numpy(dtype=float)
    arrivals = inputs["arrival_h"].to_numpy(dtype=float)
    previous_arrival = inputs.groupby("repeat_id", sort=False)["arrival_h"].shift().fillna(0)
    differences = inputs.groupby("repeat_id", sort=False)["arrival_h"].diff().fillna(0)
    durations = inputs[
        ["sampled_gap_h", "gap_h", "pre_base_h", "transit_base_h", "promised_h"]
    ].to_numpy(dtype=float)
    per_repeat = inputs.groupby("repeat_id", sort=False).size()
    checks = {
        "row_count_mismatch": abs(len(inputs) - n),
        "repeat_count_mismatch": abs(inputs["repeat_id"].nunique() - repetitions),
        "orders_per_repeat_mismatch": int((per_repeat != orders).sum()),
        "uniform_slot_count_mismatch": abs(len(states) - 4 * n),
        "global_index_mismatch": int(np.count_nonzero(global_indices != np.arange(1, 4 * n + 1))),
        "global_index_duplicate_count": len(global_indices) - len(set(global_indices.tolist())),
        "state_transition_mismatch": int(np.count_nonzero(states != expected_states)),
        "state_duplicate_count": len(states) - len(set(states.tolist())),
        "uniform_out_of_range_count": int(np.count_nonzero(~((uniforms > 0) & (uniforms < 1)))),
        "uniform_mapping_mismatch": int(np.count_nonzero(uniforms != states / M)),
        "arrival_rank_mismatch": int(np.count_nonzero(
            inputs["arrival_rank"].to_numpy(dtype=np.int64) != expected_arrival
        )),
        "arrival_rank_out_of_range_count": int(np.count_nonzero(~inputs[
            "arrival_rank"
        ].between(1, arrival_n))),
        "joint_rank_mismatch": int(np.count_nonzero(joint_ranks != expected_joint)),
        "joint_rank_out_of_range_count": int(np.count_nonzero(
            (joint_ranks < 1) | (joint_ranks > len(pool))
        )),
        "joint_triple_mismatch": int(np.count_nonzero(
            np.any(joint_actual != joint_expected, axis=1)
        )),
        "first_gap_nonzero_count": int(np.count_nonzero(gaps[first] != 0)),
        "first_arrival_nonzero_count": int(np.count_nonzero(arrivals[first] != 0)),
        "later_gap_mismatch": int(np.count_nonzero(gaps[~first] != sampled[~first])),
        "arrival_cumulative_mismatch": int(np.count_nonzero(
            np.abs(arrivals - previous_arrival.to_numpy(dtype=float) - gaps) > 1e-9
        )),
        "arrival_decrease_count": int(np.count_nonzero(differences.to_numpy() < -1e-12)),
        "invalid_arrival_time_count": int(np.count_nonzero(
            ~np.isfinite(arrivals) | (arrivals < 0)
        )),
        "invalid_duration_count": int(np.count_nonzero(~np.isfinite(durations) | (durations < 0))),
        "repeat_id_sequence_mismatch_count": int(np.count_nonzero(
            inputs["repeat_id"].to_numpy(dtype=np.int64) != np.repeat(
                np.arange(repetitions), orders
            )
        )),
        "order_index_sequence_mismatch_count": int(np.count_nonzero(
            inputs["order_index"].to_numpy(dtype=np.int64) != np.tile(
                np.arange(1, orders + 1), repetitions
            )
        )),
        "sim_id_duplicate_count": len(inputs) - inputs["sim_id"].nunique(),
        "first_uniform_policy_mismatch": int(np.count_nonzero(
            inputs["arrival_uniform_applied"].to_numpy(dtype=bool) == first
        )),
    }
    if any(checks.values()):
        failed = {name: value for name, value in checks.items() if value}
        raise ArithmeticError(f"F06 mathematical invariant violations: {failed}.")
    return checks


def build_variates_view(inputs: pd.DataFrame) -> pd.DataFrame:
    """Use the first replication's existing draws for an academic Excel view."""
    first = inputs.loc[inputs["repeat_id"] == 0]
    result = first[[
        "order_index", "u_arrival", "arrival_rank", "sampled_gap_h", "gap_h",
        "u_pre", "joint_row_index_1_based", "pre_base_h", "transit_base_h",
        "promised_h", "u_transit", "u_promised",
    ]].copy()
    result.columns = [
        "order_index", "u_arrival", "arrival_rank", "sampled_gap_h", "applied_gap_h",
        "u_pre", "joint_row_index", "generated_pre_h", "generated_transit_h",
        "generated_promised_h", "u_transit_consumed", "u_promised_consumed",
    ]
    result["method"] = "step_empirical_inverse_and_joint_row"
    return result


def build_blocks_view(plan: pd.DataFrame, orders: int) -> pd.DataFrame:
    """Expose each replication's initial state and consumed interval."""
    result = plan.rename(columns={
        "repetition_id": "repeat_id",
        "end_state": "last_consumed_state",
        "draws_per_repetition": "uniforms_consumed",
    }).copy()
    result["orders_generated"] = orders
    return result[[
        "repeat_id", "start_state", "first_consumed_index", "last_consumed_index",
        "first_consumed_state", "last_consumed_state", "uniforms_consumed",
        "orders_generated",
    ]]


def verify_csv_roundtrip(path: Path, original: pd.DataFrame) -> dict:
    """Check all 30,000 input rows after writing 17-significant-digit CSV."""
    restored = pd.read_csv(path, encoding="utf-8", float_precision="round_trip")
    if list(restored.columns) != list(original.columns) or len(restored) != len(original):
        raise ArithmeticError("simulation_inputs CSV schema or row count changed on readback.")
    integer_columns = [
        "repeat_id", "order_index", "repeat_start_state", "rng_index_arrival",
        "rng_index_pre", "rng_index_transit", "rng_index_promised", "state_arrival",
        "state_pre", "state_transit", "state_promised", "arrival_rank",
        "joint_row_index_1_based",
    ]
    integer_mismatch = sum(
        int(np.count_nonzero(restored[column].to_numpy() != original[column].to_numpy()))
        for column in integer_columns
    )
    float_columns = [
        "u_arrival", "u_pre", "u_transit", "u_promised", "sampled_gap_h",
        "gap_h", "arrival_h", "pre_base_h", "transit_base_h", "promised_h",
    ]
    max_float_difference = max(
        float(np.max(np.abs(restored[column].to_numpy() - original[column].to_numpy())))
        for column in float_columns
    )
    identity_mismatch = int(np.count_nonzero(
        restored["sim_id"].to_numpy() != original["sim_id"].to_numpy()
    ))
    policy_mismatch = int(np.count_nonzero(
        restored["arrival_uniform_applied"].to_numpy(dtype=bool)
        != original["arrival_uniform_applied"].to_numpy(dtype=bool)
    ))
    if integer_mismatch or identity_mismatch or policy_mismatch or max_float_difference > 1e-12:
        raise ArithmeticError("simulation_inputs CSV readback differs from generated values.")
    return {
        "row_count": len(restored), "integer_mismatch": integer_mismatch,
        "identity_mismatch": identity_mismatch, "policy_mismatch": policy_mismatch,
        "max_float_difference": max_float_difference,
    }


def _manifest_entry(root: Path, path: Path) -> dict:
    """Record actual output file type, byte size, digest and CSV schema."""
    entry = {
        "relative_path": path.relative_to(root).as_posix(),
        "file_type": path.suffix.lstrip(".").lower(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            entry["columns"] = next(reader)
            entry["row_count"] = sum(1 for _ in reader)
    return entry


def verify_output_manifest(root: Path, manifest: dict) -> None:
    """Re-read every F06 output and reject a mismatched or self-referential file."""
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("F06 output manifest is empty.")
    for entry in entries:
        if entry["relative_path"] == "data/metadata/F06_output_manifest.json":
            raise ValueError("F06 output manifest cannot include its own hash.")
        path = root / entry["relative_path"]
        if not path.is_file() or _manifest_entry(root, path) != entry:
            raise ArithmeticError(f"F06 output integrity mismatch: {entry['relative_path']}.")


def _as_records(frame: pd.DataFrame) -> list[dict]:
    """Convert NumPy-backed scalar table rows to JSON-friendly Python values."""
    return frame.to_dict(orient="records")


def run(root: Path) -> dict:
    """Generate F06 shared inputs, diagnostics, graphics and deterministic metadata."""
    from delivery_sim.variate_diagnostics import diagnose_variates
    from delivery_sim.variate_plots import create_plots

    prior = verify_prerequisites(root)
    empirical_df = pd.read_csv(
        root / "outputs/tables/F04_empirical_cdf.csv", float_precision="round_trip"
    )
    pool_df = pd.read_csv(
        root / "data/processed/F04_joint_service_pool.csv", float_precision="round_trip"
    )
    if len(empirical_df) != 222841 or len(pool_df) != 76215:
        raise ValueError("F04 empirical table or joint pool row count changed.")
    pool = validate_joint_pool(pool_df)
    models = {
        name: EmpiricalDistribution.from_cdf_table(empirical_df, name)
        for name in EXPECTED_MODELS
    }
    if models["interarrival_h"].n != 76214 or any(
        models[name].n != 76215 for name in EXPECTED_MODELS if name != "interarrival_h"
    ):
        raise ValueError("F04 empirical frequencies no longer match the training sample.")
    if int(models["interarrival_h"].frequencies[0]) != 420 or int(
        models["transit_h"].frequencies[0]
    ) != 5 or models["interarrival_h"].values[0] != 0 or models["transit_h"].values[0] != 0:
        raise ValueError("F04 zero atoms changed unexpectedly.")
    model_config = _read_json(root / "config/model.json")
    distributions = _read_json(root / "config/distributions.json")
    rng_config = validate_rng_config(root)
    orders = model_config["orders_per_replication"]
    repetitions = model_config["repetitions"]
    seed = rng_config["initial_seed"]
    inputs, plan, stream = build_inputs(
        models["interarrival_h"], pool, seed=seed, orders=orders, repetitions=repetitions
    )
    fixed = fixed_uniform_examples(models["interarrival_h"], pool)
    references = check_references(inputs, plan, fixed, stream)
    invariants = validate_inputs(
        inputs, pool, models["interarrival_h"].n,
        seed=seed, orders=orders, repetitions=repetitions,
    )
    support_violation = 0
    for generated, source in (
        ("sampled_gap_h", "interarrival_h"),
        ("pre_base_h", "pre_carrier_h"),
        ("transit_base_h", "transit_h"),
        ("promised_h", "promised_h"),
    ):
        values = inputs[generated].to_numpy(dtype=float)
        support = models[source].values
        support_violation += int(np.count_nonzero(
            (values < support[0]) | (values > support[-1])
        ))
    invariants["outside_empirical_support_count"] = support_violation
    if support_violation:
        raise ArithmeticError("Generated F06 duration outside F04 empirical support.")
    stats, correlations, diagnostics = diagnose_variates(empirical_df, pool, inputs)
    if diagnostics["joint_row_mismatch_count"]:
        raise ArithmeticError("F06 diagnostics found a joint historical row mismatch.")
    blocks = build_blocks_view(plan, orders)
    variates = build_variates_view(inputs)
    paths = [
        write_csv(root, "simulation_inputs.csv", inputs),
        write_csv(root, "F06_variates.csv", variates),
        write_csv(root, "F06_fixed_uniform_examples.csv", fixed),
        write_csv(root, "F06_experiment_blocks.csv", blocks),
        write_csv(root, "F06_distribution_comparison.csv", stats),
        write_csv(root, "F06_correlation_comparison.csv", correlations),
    ]
    roundtrip = verify_csv_roundtrip(paths[0], inputs)
    invariants["csv_integer_mismatch_count"] = roundtrip["integer_mismatch"]
    invariants["csv_identity_mismatch_count"] = roundtrip["identity_mismatch"]
    invariants["csv_policy_mismatch_count"] = roundtrip["policy_mismatch"]
    paths.extend(create_plots(root, empirical_df, pool, inputs, stats, correlations))
    experiment_manifest = {
        "schema_version": "F06-v1",
        "project_id": 31,
        "technical_spec_sha256": prior["sha256"]["docs/TECHNICAL_SPEC.md"],
        "model_config_sha256": prior["model_config_sha256"],
        "distribution_config_sha256": prior["distribution_config_sha256"],
        "rng_config_sha256": prior["sha256"]["config/rng.json"],
        "training_data_sha256": prior["sha256"]["data/processed/orders_train.csv"],
        "empirical_cdf_sha256": prior["sha256"]["outputs/tables/F04_empirical_cdf.csv"],
        "joint_pool_sha256": prior["sha256"]["data/processed/F04_joint_service_pool.csv"],
        "algorithm": rng_config["algorithm"],
        "multiplier": A, "increment": C, "modulus": M, "master_seed": seed,
        "repeat_count": repetitions, "orders_per_repeat": orders,
        "uniforms_per_order": 4, "total_uniforms": stream["total_uniforms"],
        "total_base_orders": len(inputs), "repeat_index_base": 0, "order_index_base": 1,
        "repeat_blocks": _as_records(blocks),
        "uniform_consumption_order": [
            "u_arrival", "u_pre", "u_transit", "u_promised"
        ],
        "unused_uniform_policy": "u_transit and u_promised consumed but unused in base model",
        "first_arrival_policy": "u_arrival consumed and sampled; gap_h=arrival_h=0 at order 1",
        "arrival_model": distributions["selected_input_models"]["interarrival_h"]["model"],
        "dependency_strategy": distributions["dependency_strategy"]["base"],
        "rank_calculation": "ceil(N*state/m)=(N*state+m-1)//m, integer exact",
        "time_unit": "hours", "scenario_factors": model_config["scenarios"],
        "common_random_numbers_policy": (
            "S0-S3 reuse each repeat_id/order_index/sim_id and all four uniforms; "
            "scenario factors apply in F07"
        ),
        "simulation_inputs_path": paths[0].relative_to(root).as_posix(),
        "simulation_inputs_sha256": sha256(paths[0]),
        "simulation_inputs_row_count": len(inputs),
        "simulation_inputs_schema": list(inputs.columns),
        "output_precision_policy": "UTF-8 CSV, %.17g floats, exact integer states",
        "limitations": [
            "Consecutive LCG blocks are disjoint by index, not proven independent",
            "F04 empirical support and row order are fixed training derivatives",
            "No F07 event simulation or scenario outcomes are computed in F06",
        ],
    }
    experiment_path = root / "data/metadata/experiment_manifest.json"
    write_json(experiment_path, experiment_manifest)
    paths.append(experiment_path)
    prior_after = verify_prerequisites(root)
    invariants["prior_file_integrity_mismatch_count"] = int(prior_after != prior)
    if prior_after != prior:
        raise ArithmeticError("F02–F05 prerequisite files changed during F06.")
    summary = {
        "schema_version": "F06-v1", "orders_generated": len(inputs),
        "uniforms_generated": stream["total_uniforms"],
        "distinct_lcg_states": stream["distinct_states"],
        "first_lcg_state": stream["first_state"],
        "last_lcg_state": stream["last_state"],
        "repeat_blocks": _as_records(blocks),
        "fixed_uniform_examples": _as_records(fixed),
        "distribution_comparisons": _as_records(stats),
        "correlation_comparisons": _as_records(correlations),
        "diagnostics": diagnostics, "reference_checks": references,
        "invariant_violation_counts": invariants,
        "csv_roundtrip": roundtrip,
        "double_rank_mismatch_count": stream["double_rank_mismatches"],
        "experiment_manifest_sha256": sha256(experiment_path),
        "simulation_inputs_sha256": sha256(paths[0]),
        "prior_integrity": prior,
        "limitations": [
            "Generated sample differs naturally from its training empirical distribution",
            "This is not independent held-out validation; validation remains F10 work",
            "Independent empirical gaps do not reproduce calendar or serial arrival patterns",
            "Joint empirical selection preserves source triple, not exact sample correlations",
            "LCG blocks are not guaranteed statistically independent",
            "No delivery, WIP or scenario KPI is calculated in F06",
        ],
    }
    summary_path = root / "data/metadata/F06_variate_summary.json"
    write_json(summary_path, summary)
    paths.append(summary_path)
    output_manifest = {
        "schema_version": "F06-v1",
        "files": [_manifest_entry(root, path) for path in paths],
    }
    manifest_path = root / "data/metadata/F06_output_manifest.json"
    write_json(manifest_path, output_manifest)
    verify_output_manifest(root, _read_json(manifest_path))
    return summary


def main() -> int:
    """Run the F06 CLI and report observed mathematical input counts."""
    root = Path(__file__).resolve().parents[2]
    try:
        summary = run(root)
    except (OSError, ValueError, ArithmeticError, KeyError, IndexError) as exc:
        print(f"F06 generate-variates ERROR: {exc}")
        return 1
    print(
        "F06 empirical variates: "
        f"orders={summary['orders_generated']}; "
        f"uniforms={summary['uniforms_generated']}; "
        f"last_state={summary['last_lcg_state']}; "
        f"sampled_zero_gaps={summary['reference_checks']['sampled_zero_count']}; "
        f"input_sha256={summary['simulation_inputs_sha256']}"
    )
    return 0
