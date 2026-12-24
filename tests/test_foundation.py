"""Foundation contract tests, without external data or later-phase results."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import delivery_sim
from delivery_sim.__main__ import validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "model.json"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the installed package through the public command line."""
    return subprocess.run(
        [sys.executable, "-m", "delivery_sim", *args],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
        cwd=ROOT,
    )


def test_import_has_version() -> None:
    assert delivery_sim.__version__ == "0.1.0"


def test_manifest_phase_and_unfitted_distributions() -> None:
    config = validate_config(CONFIG)
    assert config["status"] in {"design_only", "preprocessed"}
    assert config["selected_distributions"] is None


def test_legacy_design_manifest_still_valid(tmp_path: Path) -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["status"] = "design_only"
    config["analysis_window"] = {"start": None, "end": None}
    path = tmp_path / "design.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert validate_config(path)["status"] == "design_only"


def test_baseline_rng_and_experiment_contract() -> None:
    config = validate_config(CONFIG)
    assert config["time_unit"] == "hours"
    assert config["alpha"] == 0.05
    assert config["orders_per_replication"] == 1000
    assert config["repetitions"] == 30
    assert config["lcg"] == {"a": 16807, "c": 0, "m": 2147483647, "seed": 1}


def test_scenario_factors() -> None:
    scenarios = validate_config(CONFIG)["scenarios"]
    assert [(s, p["pre_factor"], p["transit_factor"]) for s, p in scenarios.items()] == [
        ("S0", 1.0, 1.0),
        ("S1", 0.8, 1.0),
        ("S2", 1.0, 0.8),
        ("S3", 0.8, 0.8),
    ]


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="Yapılandırma okunamadı"):
        validate_config(path)


def test_invalid_scenario_is_rejected(tmp_path: Path) -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["scenarios"]["S1"]["pre_factor"] = 0.7
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="senaryo"):
        validate_config(path)


def test_cli_version() -> None:
    result = run_cli("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == "0.1.0"


def test_cli_check_without_data() -> None:
    result = run_cli("--check")
    assert result.returncode == 0
    assert validate_config(CONFIG)["status"] in result.stdout
    assert "veri/model kontrolü yok" in result.stdout


def test_cli_bad_config_has_nonzero_exit(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[]", encoding="utf-8")
    result = run_cli("--check", "--config", str(path))
    assert result.returncode != 0
    assert "HATA:" in result.stderr
