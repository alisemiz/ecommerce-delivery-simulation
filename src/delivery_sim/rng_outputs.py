"""F05 configuration gate, LCG/KS evidence generation, and file manifest."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from delivery_sim.ks_uniformity import analyze_uniformity
from delivery_sim.rng import LCG, A, C, M, lcg_step, repeat_block_plan, skip_ahead
from delivery_sim.statistical_analysis import sha256, write_csv, write_json

SPEC_SHA256 = "685c4eb5137aa878d6ea2c9fe4786e3acdf9e28c20ce02af18ae7f11dcc6c4de"
FIRST_TEN_REFERENCE = (
    16807, 282475249, 1622650073, 984943658, 1144108930,
    470211272, 101027544, 1457850878, 1458777923, 2007237709,
)
REFERENCE_METRICS = {
    "d_plus": (0.02896970616465888, 1e-12),
    "d_minus": (0.02615806026996953, 1e-12),
    "d": (0.02896970616465888, 1e-12),
    "d_plus_rank": (801, 0),
    "d_minus_rank": (340, 0),
    "approximate_critical_value": (0.04300697617828996, 1e-12),
    "finite_sample_critical_value": (0.042776500461245, 1e-8),
    "scipy_p_value": (0.3639524423076108, 1e-8),
    "mean": (0.49796137935387036, 1e-12),
    "sample_sd": (0.28076257813823624, 1e-12),
    "thousandth_state": (522329230, 0),
}


def _read_json(path: Path) -> dict:
    """Read a JSON object with an explicit error for missing or malformed files."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return payload


def validate_rng_config(root: Path) -> dict:
    """Freeze the algorithm, seed, KS rule, and F04 consumption contract."""
    config = _read_json(root / "config/rng.json")
    required = {
        "schema_version": "F05-v1",
        "algorithm": "Park-Miller minimal standard LCG",
        "multiplier": A,
        "increment": C,
        "modulus": M,
        "initial_seed": 1,
        "uniform_mapping": "U_i = X_i / m, excluding initial seed",
        "valid_seed_range": [1, M - 1],
        "ks_sample_size": 1000,
        "alpha": 0.05,
        "ks_alternative": "two-sided",
        "ks_pvalue_method": "scipy.stats.kstest(method='exact')",
        "ks_primary_decision_rule": "REJECTED if p < alpha; NOT_REJECTED otherwise",
        "precision_policy": (
            "Integer states exact; no intermediate rounding; "
            "CSV float values use 17 significant digits"
        ),
    }
    for field, expected in required.items():
        if config.get(field) != expected or type(config.get(field)) is not type(expected):
            raise ValueError(f"Invalid RNG {field}: expected {expected!r}.")
    reference = config.get("reference_states")
    if not isinstance(reference, dict):
        raise ValueError("RNG reference_states must be an object.")
    if reference.get("first_ten") != list(FIRST_TEN_REFERENCE):
        raise ValueError("RNG first-ten reference states changed unexpectedly.")
    if reference.get("thousandth") != 522329230:
        raise ValueError("RNG thousandth reference state changed unexpectedly.")
    limitations = config.get("limitations")
    if not isinstance(limitations, list) or not limitations or not all(
        isinstance(item, str) and item for item in limitations
    ):
        raise ValueError("RNG limitations must be a nonempty list of strings.")
    model = _read_json(root / "config/model.json")
    if model.get("lcg") != {"a": A, "c": C, "m": M, "seed": 1}:
        raise ValueError("config/model.json LCG parameters disagree with F05.")
    if (model.get("orders_per_replication"), model.get("repetitions")) != (1000, 30):
        raise ValueError("F05 block plan disagrees with config/model.json.")
    distributions = _read_json(root / "config/distributions.json")
    selected = distributions.get("selected_input_models")
    if not isinstance(selected, dict):
        raise ValueError("F04 selected_input_models must be an object.")
    expected_models = {
        "interarrival_h": "empirical",
        "pre_carrier_h": "joint_empirical",
        "transit_h": "joint_empirical",
        "promised_h": "joint_empirical",
    }
    if {key: selected.get(key, {}).get("model") for key in expected_models} != expected_models:
        raise ValueError("F04 selected input models changed unexpectedly.")
    consumption = distributions.get("random_input_consumption_contract")
    if not isinstance(consumption, dict):
        raise ValueError("F04 random_input_consumption_contract must be an object.")
    if consumption.get("order") != [
        "U_arrival", "U_pre_carrier", "U_transit", "U_promised"
    ] or consumption.get("uniforms_per_order") != 4:
        raise ValueError("F04 random input consumption order changed unexpectedly.")
    return config


def verify_prior_integrity(root: Path) -> dict:
    """Verify immutable specification and every F04 manifested output."""
    spec_hash = sha256(root / "docs/TECHNICAL_SPEC.md")
    if spec_hash != SPEC_SHA256:
        raise ValueError("Technical specification SHA-256 differs from F05 prerequisite.")
    manifest = _read_json(root / "data/metadata/F04_analysis_manifest.json")
    verified = 0
    for entry in manifest.get("files", []):
        path = root / entry["relative_path"]
        if not path.is_file():
            raise ValueError(f"Missing F04 prerequisite file: {entry['relative_path']}.")
        if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"F04 prerequisite integrity mismatch: {entry['relative_path']}.")
        verified += 1
    if verified == 0:
        raise ValueError("F04 output manifest contains no files.")
    return {"technical_spec_sha256": spec_hash, "f04_manifest_file_count": verified}


def verify_sequence(records: list[dict], config: dict) -> None:
    """Check every state transition, reference vector, and open interval value."""
    if len(records) != config["ks_sample_size"]:
        raise ArithmeticError("LCG produced an unexpected sample length.")
    if [item["state"] for item in records[:10]] != config["reference_states"]["first_ten"]:
        raise ArithmeticError("First ten LCG states differ from the reference vector.")
    if records[-1]["state"] != config["reference_states"]["thousandth"]:
        raise ArithmeticError("LCG thousandth state differs from the reference vector.")
    if len({item["state"] for item in records}) != len(records):
        raise ArithmeticError("Repeated state in the 1000-draw LCG diagnostic sequence.")
    previous = config["initial_seed"]
    for index, item in enumerate(records, start=1):
        state = item["state"]
        if item["index"] != index or item["previous_state"] != previous:
            raise ArithmeticError(f"LCG state-chain index mismatch at row {index}.")
        if item["multiplier"] != A or item["increment"] != C or item["modulus"] != M:
            raise ArithmeticError(f"LCG parameters mismatch at row {index}.")
        if state != lcg_step(previous) or item["uniform"] != state / M:
            raise ArithmeticError(f"LCG formula mismatch at row {index}.")
        if type(state) is not int or not 1 <= state < M or not 0 < item["uniform"] < 1:
            raise ArithmeticError(f"LCG state or uniform range mismatch at row {index}.")
        previous = state


def verify_skip_ahead(seed: int, plan: pd.DataFrame) -> dict:
    """Cross-check modular jumps with direct stepping at small and large offsets."""
    offsets = (0, 1, 2, 10, 1000, 4000, 40000)
    state = seed
    direct = {0: state}
    for index in range(1, max(offsets) + 1):
        state = lcg_step(state)
        if index in offsets:
            direct[index] = state
    for offset in offsets:
        if skip_ahead(seed, offset) != direct[offset]:
            raise ArithmeticError(f"LCG skip-ahead mismatch at offset {offset}.")
    if int(plan.iloc[0]["start_state"]) != seed or len(plan) != 30:
        raise ArithmeticError("Replication block plan has the wrong start or row count.")
    for row in plan.itertuples(index=False):
        if row.first_consumed_state != lcg_step(row.start_state):
            raise ArithmeticError(f"Replication {row.repetition_id} first state mismatch.")
        if row.end_state != skip_ahead(seed, row.last_consumed_index):
            raise ArithmeticError(f"Replication {row.repetition_id} end state mismatch.")
        if row.last_consumed_index - row.first_consumed_index + 1 != row.draws_per_repetition:
            raise ArithmeticError(f"Replication {row.repetition_id} draw count mismatch.")
        if row.repetition_id > 0:
            prior = plan.iloc[row.repetition_id - 1]
            if (row.start_state != prior["end_state"] or
                row.first_consumed_index != prior["last_consumed_index"] + 1):
                raise ArithmeticError(f"Replication {row.repetition_id} overlaps its predecessor.")
    return {
        "direct_offsets_checked": list(offsets),
        "last_planned_index": int(plan.iloc[-1]["last_consumed_index"]),
    }


def reference_comparison(summary: dict, thousandth_state: int) -> dict:
    """Compare computed metrics to independently supplied F05 verification values."""
    compared = {}
    for name, (expected, tolerance) in REFERENCE_METRICS.items():
        observed = thousandth_state if name == "thousandth_state" else summary[name]
        difference = abs(observed - expected)
        passed = difference <= tolerance
        compared[name] = {
            "computed": observed,
            "reference": expected,
            "absolute_difference": difference,
            "absolute_tolerance": tolerance,
            "pass": passed,
        }
        if not passed:
            raise ArithmeticError(f"Independent F05 reference mismatch for {name}: {observed}.")
    return compared


def _manifest_entry(root: Path, path: Path, config_hash: str) -> dict:
    """Re-read each output and record actual bytes, digest, and CSV shape."""
    relative = path.relative_to(root).as_posix()
    entry = {
        "relative_path": relative,
        "file_type": path.suffix.lstrip(".").lower(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "rng_config_sha256": config_hash,
    }
    if path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            entry["columns"] = next(reader)
            entry["row_count"] = sum(1 for _ in reader)
    return entry


def verify_manifest(root: Path, manifest: dict) -> None:
    """Re-check manifest bytes, SHA-256, and CSV schema from disk."""
    if not manifest.get("files"):
        raise ValueError("F05 manifest contains no files.")
    for recorded in manifest["files"]:
        actual = _manifest_entry(
            root, root / recorded["relative_path"], manifest["rng_config_sha256"]
        )
        if actual != recorded:
            raise ArithmeticError(f"F05 manifest mismatch: {recorded['relative_path']}.")


def run(root: Path) -> dict:
    """Produce all F05 mathematical evidence without touching experiment streams."""
    from delivery_sim.rng_plots import create_plots

    prior = verify_prior_integrity(root)
    config = validate_rng_config(root)
    config_hash = sha256(root / "config/rng.json")
    generator = LCG(config["initial_seed"])
    records = generator.generate_records(config["ks_sample_size"])
    verify_sequence(records, config)
    sequence = pd.DataFrame.from_records(records)
    uniforms = [item["uniform"] for item in records]
    states = [item["state"] for item in records]
    steps, calculations = analyze_uniformity(uniforms, states, alpha=config["alpha"])
    if sorted(states) != steps["state"].tolist():
        raise ArithmeticError("KS sorted states do not permute the LCG sequence.")
    comparison = reference_comparison(calculations, records[-1]["state"])
    plan = repeat_block_plan(seed=config["initial_seed"])
    skip_check = verify_skip_ahead(config["initial_seed"], plan)
    summary = {
        **calculations,
        "algorithm": config["algorithm"],
        "rng_parameters": {"a": A, "c": C, "m": M},
        "seed": config["initial_seed"],
        "hypothesis": "H0: marginal distribution is Uniform(0,1)",
        "alternative": "H1: marginal distribution differs from Uniform(0,1)",
        "first_ten_states": states[:10],
        "thousandth_state": records[-1]["state"],
        "reference_comparison": comparison,
        "prior_integrity": prior,
        "skip_ahead_verification": skip_check,
        "max_pre_modulo_product": A * (M - 1) + C,
        "less_than_2_pow_53": A * (M - 1) + C < 2**53,
        "assumptions": [
            "Nominal KS calibration assumes independent continuous uniform observations",
            "Only marginal Uniform(0,1) fit is tested",
        ],
        "limitations": [
            "LCG sequence is deterministic and adjacent observations may depend on each other",
            "KS non-rejection is not proof of uniformity, independence or cryptographic security",
            "Experiment blocks are non-overlapping indices, not guaranteed independent streams",
            "Excel and AnyLogic execution is reserved for F08 and F09",
        ],
    }
    statistics_columns = [
        "count", "minimum", "maximum", "mean", "median", "sample_sd",
        "sample_variance", "q1", "q3", "repeated_state_count", "out_of_range_count",
        "lag_1_correlation", "lag_2_correlation", "lag_5_correlation",
        "uniform_theoretical_mean", "uniform_theoretical_variance", "uniform_theoretical_sd",
    ]
    paths = [root / "config/rng.json"]
    paths.append(write_csv(root, "F05_lcg_sequence.csv", sequence))
    paths.append(write_csv(root, "F05_ks_steps.csv", steps))
    statistics_frame = pd.DataFrame([{key: summary[key] for key in statistics_columns}])
    paths.append(write_csv(root, "F05_uniform_statistics.csv", statistics_frame))
    paths.append(write_csv(root, "F05_repeat_block_plan.csv", plan))
    summary_path = root / "data/metadata/F05_ks_summary.json"
    write_json(summary_path, summary)
    paths.append(summary_path)
    paths.extend(create_plots(root, sequence, steps, summary))
    manifest = {
        "schema_version": "F05-v1",
        "rng_config_sha256": config_hash,
        "technical_spec_sha256": prior["technical_spec_sha256"],
        "files": [_manifest_entry(root, path, config_hash) for path in paths],
    }
    manifest_path = root / "data/metadata/F05_rng_manifest.json"
    write_json(manifest_path, manifest)
    verify_manifest(root, _read_json(manifest_path))
    return summary


def main() -> int:
    """CLI entry point for the F05 evidence generation task."""
    root = Path(__file__).resolve().parents[2]
    try:
        result = run(root)
    except (OSError, ValueError, ArithmeticError, KeyError) as exc:
        print(f"F05 generate-rng ERROR: {exc}")
        return 1
    print(
        "F05 LCG/KS: "
        f"N={result['sample_size']}; D+={result['d_plus']:.12f}; "
        f"D-={result['d_minus']:.12f}; D={result['d']:.12f}; "
        f"exact p={result['scipy_p_value']:.12f}; "
        f"alpha={result['alpha']}; decision={result['primary_decision']}"
    )
    return 0
