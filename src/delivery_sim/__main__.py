"""Data-free foundation checks; later phases add separate commands."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from delivery_sim import __version__


def validate_config(path: Path) -> dict:
    """Check shared F00 constants and either design or F02-preprocessed state."""
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Yapılandırma okunamadı: {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Yapılandırma nesne olmalıdır.")
    status = config.get("status")
    if status not in {"design_only", "preprocessed"}:
        raise ValueError(f"Geçersiz status: {status!r}")
    required = {
        "time_unit": "hours",
        "alpha": 0.05,
        "orders_per_replication": 1000,
        "repetitions": 30,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"Geçersiz {key}: beklenen {expected!r}")
    if config.get("lcg") != {"a": 16807, "c": 0, "m": 2147483647, "seed": 1}:
        raise ValueError("Geçersiz lcg başlangıç parametreleri.")
    if config.get("selected_distributions") is not None:
        raise ValueError("F02 dağılımları henüz seçilmemiş olmalıdır.")
    scenarios = {
        "S0": {"pre_factor": 1.0, "transit_factor": 1.0},
        "S1": {"pre_factor": 0.8, "transit_factor": 1.0},
        "S2": {"pre_factor": 1.0, "transit_factor": 0.8},
        "S3": {"pre_factor": 0.8, "transit_factor": 0.8},
    }
    if config.get("scenarios") != scenarios:
        raise ValueError("Geçersiz senaryo faktörleri.")
    if status == "design_only":
        if config.get("analysis_window") != {"start": None, "end": None}:
            raise ValueError("Tasarım aşamasında analiz penceresi boş olmalıdır.")
    else:
        window = config.get("analysis_window", {})
        try:
            start = datetime.fromisoformat(window["start"])
            end = datetime.fromisoformat(window["end"])
            split = datetime.fromisoformat(config["split_boundary"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("F02 pencere veya ayrım sınırı geçersiz.") from exc
        if not (start < split < end and window.get("end_exclusive") is True):
            raise ValueError("F02 pencere ve ayrım sırası geçersiz.")
        source = config.get("data_source", {})
        if not (source.get("version") == 2 and len(source.get("raw_sha256", "")) == 64):
            raise ValueError("F02 kaynak kaydı geçersiz.")
        if config.get("preserve_zero_durations") is not True:
            raise ValueError("F02 sıfır süre koruma ayarı geçersiz.")
    return config


def main() -> int:
    """Run one data-free CLI command."""
    if len(sys.argv) > 1 and sys.argv[1] == "validate-data":
        from delivery_sim.data_validation import main as validate_data_main

        return validate_data_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "preprocess-data":
        from delivery_sim.preprocessing import main as preprocess_main

        return preprocess_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "analyze-data":
        from delivery_sim.statistical_analysis import main as analyze_main

        return analyze_main()
    if len(sys.argv) > 1 and sys.argv[1] == "fit-distributions":
        from delivery_sim.distribution_fitting import main as fit_main

        return fit_main()
    if len(sys.argv) > 1 and sys.argv[1] == "generate-rng":
        from delivery_sim.rng_outputs import main as generate_rng_main

        return generate_rng_main()
    if len(sys.argv) > 1 and sys.argv[1] == "generate-variates":
        from delivery_sim.experiment_inputs import main as generate_variates_main

        return generate_variates_main()
    if len(sys.argv) > 1 and sys.argv[1] == "run-simulation":
        from delivery_sim.simulation_outputs import main as simulation_main

        return simulation_main()
    if len(sys.argv) > 1 and sys.argv[1] == "build-excel":
        from delivery_sim.excel_workbook import main as excel_main

        return excel_main()
    if len(sys.argv) > 1 and sys.argv[1] == "verify-excel":
        from subprocess import run

        script = Path(__file__).resolve().parents[2] / "scripts" / "verify_f08_excel.py"
        if not script.is_file():
            print("Excel doğrulaması özel çalışma kitabını ve denetim betiğini gerektirir.",
                  file=sys.stderr)
            return 2
        return run([sys.executable, str(script)], check=False).returncode
    parser = argparse.ArgumentParser(description="Ürün teslimat simülasyonu F00 kontrolleri")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", action="store_true", help="Paket sürümünü göster")
    group.add_argument("--check", action="store_true", help="F00 yapılandırmasını kontrol et")
    parser.add_argument("--config", type=Path, help="Denetlenecek JSON dosyası")
    args = parser.parse_args()
    if args.version:
        print(__version__)
        return 0
    config_path = args.config or Path(__file__).resolve().parents[2] / "config" / "model.json"
    try:
        config = validate_config(config_path)
    except ValueError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1
    print(
        f"Yapılandırma geçerli: {config_path.name} "
        f"({config['status']}; veri/model kontrolü yok)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
