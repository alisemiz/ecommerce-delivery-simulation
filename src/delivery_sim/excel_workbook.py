"""Build the standalone F08 Excel 2016 workbook from frozen project inputs."""

# Workbook prose, full SHA-256 values and Excel references intentionally exceed 100 columns.
# ruff: noqa: E501

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.workbook.properties import CalcProperties

from delivery_sim.experiment_inputs import verify_output_manifest, verify_prerequisites
from delivery_sim.statistical_analysis import sha256

ROOT = Path(__file__).resolve().parents[2]
START = 4
END = 1003
BLUE = "174A73"
GREEN = "145A48"
PALE = "E7F2EE"
SOURCE = "202020"
FORMULA = "145F9B"
REFERENCE = "9B5E19"


def rows(relative: str) -> list[dict[str, str]]:
    """Load a frozen CSV as records without altering its row order."""
    with (ROOT / relative).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value: str | None) -> int | float | None:
    """Keep absent source values blank and numeric values numeric."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return float(value)


def formula(ws, expression: str) -> WriteOnlyCell:
    """Mark a live calculation visually distinct from imported values."""
    # ECMA-376 future-function markers are required for these Excel 2016
    # functions when formulas are written directly to OOXML by openpyxl.
    for name in (
        "STDEV.S",
        "VAR.S",
        "PERCENTILE.INC",
        "CHISQ.DIST.RT",
        "CHISQ.INV.RT",
        "T.INV.2T",
    ):
        expression = expression.replace(f"{name}(", f"_xlfn.{name}(")
    cell = WriteOnlyCell(ws, value=expression)
    cell.font = Font(name="Aptos", size=10, color=FORMULA)
    return cell


def source(ws, value, *, reference: bool = False) -> WriteOnlyCell:
    """Mark source or Python reference values in the corresponding palette."""
    cell = WriteOnlyCell(ws, value=value)
    cell.font = Font(name="Aptos", size=10, color=REFERENCE if reference else SOURCE)
    return cell


def new_sheet(wb: Workbook, name: str, title: str, note: str, headers: list[str]):
    """Add an accessible titled table with frozen headings and a filter."""
    ws = wb.create_sheet(name)
    title_cell = WriteOnlyCell(ws, value=title)
    title_cell.font = Font(name="Aptos", size=15, bold=True, color="FFFFFF")
    title_cell.fill = PatternFill("solid", fgColor=GREEN)
    ws.append([title_cell])
    note_cell = WriteOnlyCell(ws, value=note)
    note_cell.font = Font(name="Aptos", size=10, color=BLUE)
    ws.append([note_cell])
    heading = []
    for label in headers:
        cell = WriteOnlyCell(ws, value=label)
        cell.font = Font(name="Aptos", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=BLUE)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        heading.append(cell)
    ws.append(heading)
    ws.freeze_panes = "A4"
    ws.sheet_view.showGridLines = False
    ws.row_dimensions[1].height = 27
    ws.row_dimensions[2].height = 28
    ws.row_dimensions[3].height = 32
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    for i, label in enumerate(headers, 1):
        from openpyxl.utils import get_column_letter

        ws.column_dimensions[get_column_letter(i)].width = min(26, max(12, len(label) + 3))
    return ws


def add_bar(
    ws,
    title: str,
    data_col: int,
    label_col: int,
    first: int,
    last: int,
    anchor: str,
    *,
    y_axis: str = "Değer",
) -> None:
    """Use live worksheet cells as chart series and categories."""
    chart = BarChart()
    chart.title = title
    chart.y_axis.title = y_axis
    chart.x_axis.title = "Sınıf / senaryo"
    chart.style = 10
    chart.width = 16
    chart.height = 8
    chart.add_data(
        Reference(ws, min_col=data_col, min_row=first - 1, max_row=last), titles_from_data=True
    )
    chart.set_categories(Reference(ws, min_col=label_col, min_row=first, max_row=last))
    ws.add_chart(chart, anchor)


def prior_integrity() -> dict[str, int]:
    """Verify all frozen F02-F07 manifests and F08 prompt reference hashes."""
    counts = verify_prerequisites(ROOT)
    expected = {
        "docs/TECHNICAL_SPEC.md": "685c4eb5137aa878d6ea2c9fe4786e3acdf9e28c20ce02af18ae7f11dcc6c4de",
        "outputs/tables/simulation_inputs.csv": "5bca0a7a66552264d274a20955766be8ce424d7fb8c396975829636aa6802641",
        "data/metadata/experiment_manifest.json": "2c66a1f7ac561fe0ea98fcb0174a5ea865e0181b634f42a6f568bbcc905786c6",
        "outputs/tables/F07_reference_results.csv": "ddb9791e4fc7340a723c271c9a374ec9148859a0962aec6edb3e5fbf9b9f9ada",
        "outputs/tables/F07_reference_kpis.csv": "11c02a43dbbded641f809c5ae234be789ec6d0d5e770e1e174b28e518d80b8ac",
        "outputs/tables/F07_replication_kpis.csv": "4316ed8b0dae64ccb240b59456f28db63324165c88ad0f285de65679e246d894",
        "outputs/tables/F07_scenario_summary.csv": "714c46cca526d7319e27479163c0e173f4408937f5effe5e62e6f7c84ec86dd5",
        "data/metadata/F07_simulation_summary.json": "1c1dc1ca1bfc306c3e5d72e9e3a5209f682ae995b4926a4930e7ccd0d717edec",
    }
    for relative, digest in expected.items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"F08 prior byte mismatch: {relative}")
    for name in (
        "F06_output_manifest.json",
        "F07_simulation_manifest.json",
        "F07_reference_manifest.json",
    ):
        manifest = json.loads((ROOT / "data/metadata" / name).read_text(encoding="utf-8"))
        verify_output_manifest(ROOT, manifest)
        counts[name] = len(manifest["files"])
    return counts


def build(target: Path | None = None) -> Path:
    """Create all source, calculation, verification and chart sheets."""
    prior_integrity()
    wb = Workbook(write_only=True)
    wb.calculation = CalcProperties(
        calcMode="auto", fullCalcOnLoad=True, forceFullCalc=True, calcOnSave=True
    )
    model = json.loads((ROOT / "config/model.json").read_text(encoding="utf-8"))
    f03 = {r["variable"]: r for r in rows("outputs/tables/F03_descriptive_statistics.csv")}
    f04_bins = rows("outputs/tables/chi_square_bins.csv")
    f04_fits = rows("outputs/tables/distribution_fits.csv")
    f04_summary = {
        (r["variable"], r["candidate"]): r
        for r in rows("outputs/tables/F04_chi_square_summary.csv")
    }
    f05 = rows("outputs/tables/F05_lcg_sequence.csv")
    f05_ks = rows("outputs/tables/F05_ks_steps.csv")
    ref_inputs = rows("outputs/tables/F07_reference_inputs.csv")
    ref_results = rows("outputs/tables/F07_reference_results.csv")
    ref_kpis = rows("outputs/tables/F07_reference_kpis.csv")
    replication = rows("outputs/tables/F07_replication_kpis.csv")

    guide = new_sheet(
        wb,
        "Kilavuz",
        "Ürün Teslimat Simülasyonu | Product Delivery Simulation",
        "Proje 31 · Ali Semiz · yüksek lisans · F08 hesaplama kitabı",
        ["Konu", "Açıklama"],
    )
    guide_rows = [
        (
            "Akademik amaç",
            "Olist sipariş gelişleri ve teslim süresi için açık, denetlenebilir simülasyon.",
        ),
        (
            "Kaynak",
            "Olist Brazilian E-Commerce Public Dataset, Kaggle v2; https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        ),
        (
            "Lisans",
            "CC BY-NC-SA 4.0; türev paylaşımında atıf, ticari olmayan kullanım ve aynı lisans koşulları.",
        ),
        (
            "Pencere",
            "[2017-02-01, 2018-09-01); kronolojik eğitim 76.215, ayrılmış doğrulama 19.054. Doğrulama değerleri bu kitapta yok.",
        ),
        (
            "Akış",
            "Source → kargo öncesi gecikme → taşıma gecikmesi → teslim. Süreler geçen zamandır; kaynak kapasitesi sınırsızdır.",
        ),
        ("Birim", "Saat; SLA ve WIP için kanonik zaman 0,2 saniyelik tick, saatte 18.000 tick."),
        (
            "Senaryolar",
            "S0 temel; S1 pre ×0,8; S2 transit ×0,8; S3 her iki aşama ×0,8. Aynı dört uniform paylaşılır.",
        ),
        (
            "RNG",
            "Park–Miller LCG, a=16807, c=0, m=2147483647, seed=1. 1.000 KS sayısı ve 4.000 deney durumu aynı başlangıcı kullanır.",
        ),
        (
            "Dönüşüm",
            "Geliş için frekanslı ampirik ters CDF; üç süre aynı ortak havuz satırından. İlk U_arrival tüketilir, uygulanan gap sıfırdır.",
        ),
        (
            "Sayfa sırası",
            "Parametreler → Veri/Istatistik/Dagilim_Kare → LCG/KS → Ampirik_CDF/havuzlar → Deney_LCG/Donusum → Sim_S0..S3/WIP → KPI/Tekrarlar → Dogrulama.",
        ),
        (
            "Hücre renkleri",
            "Siyah: eğitim/kaynak; mavi: canlı Excel formülü; turuncu: Python referansı. Başlıklar laciverttir.",
        ),
        (
            "Yeniden hesaplama",
            "Excel 2016: Otomatik hesaplama ve Ctrl+Alt+Shift+F9; sonra kaydet. Kod: scripts/recalculate_excel.ps1.",
        ),
        (
            "PASS/FAIL",
            "Dogrulama PASS tam kimlik/sayı veya saat toleransı içinde eşitliktir. FAIL hesap ya da kaynak farkını gösterir.",
        ),
        (
            "Referans kapsamı",
            "Python_Referans yalnız sabit F06/F07 girdi ve referans tekrar içindir; parametre değişince otomatik güncellenmez.",
        ),
        (
            "Sınırlılıklar",
            "Yalnız teslim edilmiş Olist kohortu, ampirik sonlu destek, takvim bağımlılığı ve LCG bağımsızlığı sınırlıdır. F10 held-out doğrulama değildir.",
        ),
        (
            "Yardımcı sayfalar",
            "Ampirik_CDF, Gelis_Havuzu, Ortak_Havuz, Deney_LCG, Kare_Siniflari, WIP, Python_Referans ve Fixture kaynak/denetim amaçlıdır.",
        ),
    ]
    for row in guide_rows:
        guide.append([source(guide, row[0]), source(guide, row[1])])
    guide.column_dimensions["A"].width = 27
    guide.column_dimensions["B"].width = 112
    guide.auto_filter.ref = f"A3:B{3 + len(guide_rows)}"

    params = new_sheet(
        wb,
        "Parametreler",
        "Merkezi deney parametreleri",
        "Kaynak: config/model.json, config/rng.json ve F06 deney manifesti",
        ["Parametre", "Değer", "Kaynak / anlam", "Ek"],
    )
    par = [
        ("project_number", 31),
        ("a", 16807),
        ("c", 0),
        ("m", 2147483647),
        ("seed", 1),
        ("ks_n", 1000),
        ("alpha", 0.05),
        ("orders_per_repeat", 1000),
        ("repeat_count", 30),
        ("uniforms_per_order", 4),
        ("reference_repeat", 0),
        ("arrival_pool_n", 76214),
        ("joint_pool_n", 76215),
        ("seconds_per_hour", 3600),
        ("ticks_per_hour", 18000),
    ]
    for name, value in par:
        params.append([source(params, name), source(params, value), "Sabit F06/F07 sözleşmesi"])
    params.append([])
    params.append(
        ["Senaryo", "Pre faktörü", "Transit faktörü", "Pre tick çarpanı", "Transit tick çarpanı"]
    )
    for name, factors in model["scenarios"].items():
        params.append(
            [
                name,
                factors["pre_factor"],
                factors["transit_factor"],
                int(5 * factors["pre_factor"]),
                int(5 * factors["transit_factor"]),
            ]
        )
    params.append([])
    for name, method in (
        ("Geliş", "Ampirik ters CDF"),
        ("Pre", "Ortak ampirik"),
        ("Transit", "Ortak ampirik"),
        ("Vaat", "Ortak ampirik"),
    ):
        params.append([name, method])
    params.column_dimensions["A"].width = 26
    params.column_dimensions["B"].width = 22
    params.column_dimensions["C"].width = 35

    train = new_sheet(
        wb,
        "Veri",
        "Eğitim siparişleri | anonim yerel sıra",
        "76.215 eğitim siparişi; ilk interarrival boş kalır; doğrulama kohortu F10 için ayrılmıştır.",
        [
            "split",
            "local_index",
            "purchase_timestamp",
            "interarrival_h",
            "pre_carrier_h",
            "transit_h",
            "total_h",
            "promised_h",
            "late_h",
            "on_time",
        ],
    )
    for i, record in enumerate(rows("data/processed/orders_train.csv"), 1):
        train.append(
            [
                "train",
                i,
                record["purchase_timestamp"],
                number(record["interarrival_h"]),
                number(record["pre_carrier_h"]),
                number(record["transit_h"]),
                number(record["total_h"]),
                number(record["promised_h"]),
                number(record["late_h"]),
                number(record["on_time"]),
            ]
        )
    train.auto_filter.ref = "A3:J76218"

    stats_headers = [
        "Değişken",
        "N",
        "Eksik",
        "Sıfır",
        "Sıfır oranı",
        "Min",
        "Max",
        "Ortalama",
        "SD örnek",
        "Varyans",
        "Medyan",
        "Q1",
        "Q3",
        "P90",
        "P95",
        "P99",
        "Çarpıklık",
        "Basıklık",
        "Python ortalama",
        "Fark",
    ]
    stat = new_sheet(
        wb,
        "Istatistik",
        "Eğitim istatistikleri ve histogramlar",
        "Mavi hesaplar Veri sayfasındaki gerçek eğitim değerlerinden; 17 basamaklı kaynak Excel'de 15 basamağa yuvarlanabilir.",
        stats_headers,
    )
    stat_var = [
        ("interarrival_h", "D"),
        ("pre_carrier_h", "E"),
        ("transit_h", "F"),
        ("promised_h", "H"),
        ("total_h", "G"),
        ("late_h", "I"),
        ("on_time", "J"),
    ]
    for j, (name, col) in enumerate(stat_var, START):
        rng = f"Veri!${col}$4:${col}$76218"
        stat.append(
            [
                name,
                formula(stat, f"=COUNT({rng})"),
                formula(stat, f"=Parametreler!$B$16-B{j}"),
                formula(stat, f"=COUNTIF({rng},0)"),
                formula(stat, f'=IF(B{j}=0,"NA",D{j}/B{j})'),
                formula(stat, f"=MIN({rng})"),
                formula(stat, f"=MAX({rng})"),
                formula(stat, f"=AVERAGE({rng})"),
                formula(stat, f"=STDEV.S({rng})"),
                formula(stat, f"=VAR.S({rng})"),
                formula(stat, f"=MEDIAN({rng})"),
                formula(stat, f"=PERCENTILE.INC({rng},0.25)"),
                formula(stat, f"=PERCENTILE.INC({rng},0.75)"),
                formula(stat, f"=PERCENTILE.INC({rng},0.9)"),
                formula(stat, f"=PERCENTILE.INC({rng},0.95)"),
                formula(stat, f"=PERCENTILE.INC({rng},0.99)"),
                formula(stat, f"=SKEW({rng})"),
                formula(stat, f"=KURT({rng})"),
                source(stat, number(f03[name]["mean"]), reference=True) if name in f03 else None,
                formula(stat, f'=IF(ISNUMBER(S{j}),H{j}-S{j},"NA")'),
            ]
        )
    for _ in range(9):
        stat.append([])
    hist_head = 20
    stat.append(
        [
            "Histogram değişken",
            "Sol sınır",
            "Sağ sınır",
            "Frekans",
            "F03 referans",
            "Fark",
            "Sınır politikası",
        ]
    )
    hist_rows = rows("outputs/tables/F03_histogram_bins.csv")
    hist_spans: dict[str, tuple[int, int]] = {}
    for j, item in enumerate(hist_rows, hist_head + 1):
        name = item["variable"]
        col = dict(stat_var)[name]
        rng = f"Veri!${col}$4:${col}$76218"
        low = number(item["bin_lower"])
        high = number(item["bin_upper"])
        if name not in hist_spans:
            hist_spans[name] = (j, j)
        else:
            hist_spans[name] = (hist_spans[name][0], j)
        last = j == hist_head + len(hist_rows) or hist_rows[j - hist_head]["variable"] != name
        op = "<=" if last else "<"
        stat.append(
            [
                name,
                low,
                high,
                formula(stat, f'=COUNTIFS({rng},">="&B{j},{rng},"{op}"&C{j})'),
                source(stat, number(item["frequency"]), reference=True),
                formula(stat, f"=D{j}-E{j}"),
                "[sol,sağ]" if last else "[sol,sağ)",
            ]
        )
    for k, name in enumerate(("interarrival_h", "pre_carrier_h", "transit_h", "promised_h")):
        a, b = hist_spans[name]
        add_bar(
            stat,
            f"{name} | eğitim histogramı (saat)",
            4,
            2,
            a,
            b,
            f"I{hist_head + k * 16}",
            y_axis="Sipariş",
        )
    stat.auto_filter.ref = f"A20:G{hist_head + len(hist_rows)}"

    # Keep the entire F04 empirical table, with only four bounded audit formulas.
    cdf = new_sheet(
        wb,
        "Ampirik_CDF",
        "F04 ampirik CDF atomları",
        "Kaynak: F04_empirical_cdf.csv; formüller grup sonunda kümülatif frekans/olasılığı denetler.",
        [
            "variable",
            "observed_value",
            "frequency",
            "cumulative_frequency",
            "cumulative_probability",
            "frekans_farkı",
            "olasılık_farkı",
        ],
    )
    arrival_values = []
    cdf_group_start = 4
    previous_name = None
    cdf_records = rows("outputs/tables/F04_empirical_cdf.csv")
    for j, item in enumerate(cdf_records, START):
        name = item["variable"]
        if name != previous_name:
            cdf_group_start = j
            previous_name = name
        if name == "interarrival_h":
            arrival_values.extend([float(item["observed_value"])] * int(item["frequency"]))
        end_group = (
            j == START + len(cdf_records) - 1 or cdf_records[j - START + 1]["variable"] != name
        )
        check_f = formula(cdf, f"=D{j}-SUM(C{cdf_group_start}:C{j})") if end_group else None
        n = 76214 if name == "interarrival_h" else 76215
        check_p = formula(cdf, f"=E{j}-D{j}/{n}") if end_group else None
        cdf.append(
            [
                name,
                number(item["observed_value"]),
                number(item["frequency"]),
                number(item["cumulative_frequency"]),
                number(item["cumulative_probability"]),
                check_f,
                check_p,
            ]
        )
    cdf.auto_filter.ref = f"A3:G{3 + len(cdf_records)}"
    if len(arrival_values) != 76214 or arrival_values.count(0.0) != 420:
        raise ValueError("F04 arrival pool count/zero mass mismatch")

    arrival_pool = new_sheet(
        wb,
        "Gelis_Havuzu",
        "Sıralı geliş aralığı gözlemleri",
        "76.214 gerçek eğitim geliş aralığı; F04 frekansları kadar tekrar; sıfır=420.",
        ["rank", "interarrival_h"],
    )
    for j, value in enumerate(arrival_values, 1):
        arrival_pool.append([j, value])
    arrival_pool.append(["Sıfır denetimi", formula(arrival_pool, "=COUNTIF(B4:B76217,0)")])
    arrival_pool.auto_filter.ref = "A3:B76217"

    joint = new_sheet(
        wb,
        "Ortak_Havuz",
        "Eğitimden ortak süre üçlüleri",
        "Kaynak: F04_joint_service_pool.csv; sıra korunur, ayrı marjinal çekim yapılmaz.",
        ["joint_row_index_1_based", "pre_carrier_h", "transit_h", "promised_h"],
    )
    for record in rows("data/processed/F04_joint_service_pool.csv"):
        joint.append(
            [
                int(record["joint_row_index_1_based"]),
                number(record["pre_carrier_h"]),
                number(record["transit_h"]),
                number(record["promised_h"]),
            ]
        )
    joint.auto_filter.ref = "A3:D76218"

    # Python reference values remain isolated from every production formula.
    pyref = new_sheet(
        wb,
        "Python_Referans",
        "Dondurulmuş Python referansları",
        "Turuncu hücreler F05/F06/F07 CSV kaynağıdır; hesap formüllerine girdi olmaz.",
        list(ref_results[0]),
    )
    for record in ref_results:
        pyref.append(
            [
                source(
                    pyref, number(v) if k not in {"scenario_id", "sim_id"} else v, reference=True
                )
                for k, v in record.items()
            ]
        )
    pyref.append([])
    pyref.append(["F06 referans girdi, repeat_id=0"])
    pyref.append(list(ref_inputs[0]))
    for record in ref_inputs:
        pyref.append(
            [
                source(
                    pyref,
                    number(v) if k != "sim_id" and k != "arrival_uniform_applied" else v,
                    reference=True,
                )
                for k, v in record.items()
            ]
        )
    pyref.append([])
    pyref.append(["F05 ilk 1000 durum"])
    pyref.append(["index", "state", "uniform"])
    for record in f05:
        pyref.append([int(record["index"]), int(record["state"]), float(record["uniform"])])
    pyref.append([])
    pyref.append(["F06 deney 4000 durumu"])
    pyref.append(["index", "state"])
    for record in ref_inputs:
        for k in ("state_arrival", "state_pre", "state_transit", "state_promised"):
            pyref.append([None, int(record[k])])
    pyref.append([])
    pyref.append(["F07 repeat=0 KPI"])
    pyref.append(list(ref_kpis[0]))
    for record in ref_kpis:
        pyref.append(
            [
                source(pyref, number(v) if k != "scenario_id" else v, reference=True)
                for k, v in record.items()
            ]
        )
    pyref.append([])
    pyref.append(["F05 KS adımları"])
    pyref.append(list(f05_ks[0]))
    for record in f05_ks:
        pyref.append([number(v) if v not in ("True", "False") else v for v in record.values()])
    pyref.auto_filter.ref = "A3:U4003"

    lcg = new_sheet(
        wb,
        "LCG",
        "Park–Miller LCG | 1.000 sayı",
        "X0=1 kaynak seed; X_i=MOD(a×X_previous+c,m). Python sütunu yalnız karşılaştırmadır.",
        ["i", "X_previous", "a", "c", "m", "X_i", "U_i", "Python X_i", "Durum"],
    )
    for i in range(1, 1001):
        r = i + 3
        prev = "=Parametreler!$B$8" if i == 1 else f"=F{r - 1}"
        lcg.append(
            [
                i,
                formula(lcg, prev),
                formula(lcg, "=Parametreler!$B$5"),
                formula(lcg, "=Parametreler!$B$6"),
                formula(lcg, "=Parametreler!$B$7"),
                formula(lcg, f"=MOD(C{r}*B{r}+D{r},E{r})"),
                formula(lcg, f"=F{r}/E{r}"),
                formula(lcg, f"=Python_Referans!B{5009 + i}"),
                formula(lcg, f'=IF(F{r}=H{r},"PASS","FAIL")'),
            ]
        )
    lcg.append(["1.000 eşleşme", formula(lcg, '=COUNTIF(I4:I1003,"PASS")')])
    lcg.auto_filter.ref = "A3:I1003"
    lcg_chart = LineChart()
    lcg_chart.title = "LCG uniform dizisi | ilk 1.000"
    lcg_chart.y_axis.title = "U_i"
    lcg_chart.x_axis.title = "i"
    lcg_chart.add_data(Reference(lcg, min_col=7, min_row=3, max_row=1003), titles_from_data=True)
    lcg_chart.set_categories(Reference(lcg, min_col=1, min_row=4, max_row=1003))
    lcg_chart.width, lcg_chart.height = 17, 8
    lcg.add_chart(lcg_chart, "K4")

    ks = new_sheet(
        wb,
        "KS",
        "Kolmogorov–Smirnov | ilk 1.000 LCG uniformu",
        "D istatistiği Excel SMALL/MAX ile; exact p ve sonlu kritik değer SciPy kaynaklıdır.",
        [
            "i",
            "U_sorted",
            "i/N",
            "(i-1)/N",
            "F(U)",
            "D_plus",
            "D_minus",
            "Python D_plus",
            "Python D_minus",
            "Adım",
        ],
    )
    for i in range(1, 1001):
        r = i + 3
        ref_r = 10022 + i
        ks.append(
            [
                i,
                formula(ks, f"=SMALL(LCG!$G$4:$G$1003,A{r})"),
                formula(ks, f"=A{r}/Parametreler!$B$9"),
                formula(ks, f"=(A{r}-1)/Parametreler!$B$9"),
                formula(ks, f"=B{r}"),
                formula(ks, f"=C{r}-E{r}"),
                formula(ks, f"=E{r}-D{r}"),
                formula(ks, f"=Python_Referans!H{ref_r}"),
                formula(ks, f"=Python_Referans!I{ref_r}"),
                formula(ks, f'=IF(AND(ABS(F{r}-H{r})<1E-12,ABS(G{r}-I{r})<1E-12),"PASS","FAIL")'),
            ]
        )
    ks.append([])
    ks.append(["D+", formula(ks, "=MAX(F4:F1003)"), "Python", 0.02896970616465888])
    ks.append(["D−", formula(ks, "=MAX(G4:G1003)"), "Python", 0.02615806026996953])
    ks.append(["D", formula(ks, "=MAX(B1005:B1006)"), "Python", 0.02896970616465888])
    ks.append(
        [
            "Yaklaşık kritik",
            formula(ks, "=1.36/SQRT(Parametreler!$B$9)"),
            "Python",
            0.04300697617828996,
        ]
    )
    ks.append(["Yaklaşık karar", formula(ks, '=IF(B1007<B1008,"NOT_REJECTED","REJECTED")')])
    ks.append(["Sonlu kritik | SciPy", 0.042776500461245])
    ks.append(["Exact p | SciPy", 0.3639524423076108])
    ks.append(
        ["Exact karar", formula(ks, '=IF(B1011<Parametreler!$B$10,"REJECTED","NOT_REJECTED")')]
    )
    ks.auto_filter.ref = "A3:J1003"
    ks_chart = LineChart()
    ks_chart.title = "KS sıralı ampirik uniformlar"
    ks_chart.y_axis.title = "U_(i) ve i/N"
    ks_chart.x_axis.title = "i"
    ks_chart.add_data(
        Reference(ks, min_col=2, max_col=3, min_row=3, max_row=1003), titles_from_data=True
    )
    ks_chart.set_categories(Reference(ks, min_col=1, min_row=4, max_row=1003))
    ks_chart.width, ks_chart.height = 17, 8
    ks.add_chart(ks_chart, "L4")

    # Distribution fit rows are aligned with a contiguous group of F04 final bins.
    bins_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for item in f04_bins:
        bins_by_key[(item["variable"], item["candidate"])].append(item)
    kare = new_sheet(
        wb,
        "Kare_Siniflari",
        "F04 nihai Ki-kare sınıfları",
        "O ve p F04 kaynağı; E=N×p ve katkı=(O−E)^2/E canlı Excel formülleridir.",
        [
            "variable",
            "candidate",
            "bin_id",
            "lower",
            "upper",
            "zero_atom",
            "boundary_rule",
            "O",
            "p kaynak",
            "E formül",
            "χ² katkı",
            "E Python",
            "χ² Python",
            "merged_from",
        ],
    )
    fit_sheet = new_sheet(
        wb,
        "Dagilim_Kare",
        "20 parametrik aday | nominal Ki-kare",
        "MLE parametreleri Python kaynağı; χ², df, p, kritik ve karar Excel hesaplamasıdır. 20/20 ret F04 referansıdır.",
        [
            "variable",
            "candidate",
            "MLE parameters | Python",
            "N",
            "q",
            "logL",
            "AIC",
            "BIC",
            "fit status",
            "ilk sınıf",
            "son sınıf",
            "χ² Excel",
            "K",
            "df",
            "p Excel",
            "kritik Excel",
            "karar Excel",
            "χ² Python",
            "p Python",
            "karar Python",
        ],
    )
    bin_row = 4
    for j, fit in enumerate(f04_fits, START):
        key = (fit["variable"], fit["candidate"])
        group = bins_by_key[key]
        first, last = bin_row, bin_row + len(group) - 1
        summary = f04_summary[key]
        for item in group:
            r = bin_row
            kare.append(
                [
                    item["variable"],
                    item["candidate"],
                    int(item["bin_id"]),
                    number(item["lower_bound"])
                    if "Infinity" not in item["lower_bound"]
                    else item["lower_bound"],
                    number(item["upper_bound"])
                    if "Infinity" not in item["upper_bound"]
                    else item["upper_bound"],
                    item["includes_zero_atom"],
                    item["boundary_rule"],
                    int(item["observed_count"]),
                    float(item["expected_probability"]),
                    formula(kare, f"=Dagilim_Kare!D{j}*I{r}"),
                    formula(kare, f"=(H{r}-J{r})^2/J{r}"),
                    float(item["expected_count"]),
                    float(item["chi_square_contribution"]),
                    item["merged_from"],
                ]
            )
            bin_row += 1
        fit_sheet.append(
            [
                fit["variable"],
                fit["candidate"],
                fit["parameters"],
                int(summary["n"]),
                int(summary["free_parameters"]),
                number(fit["log_likelihood"]),
                number(fit["aic"]),
                number(fit["bic"]),
                fit["fit_status"],
                first,
                last,
                formula(fit_sheet, f"=SUM(Kare_Siniflari!K{first}:K{last})"),
                formula(fit_sheet, f"=K{j}-J{j}+1"),
                formula(fit_sheet, f"=M{j}-1-E{j}"),
                formula(fit_sheet, f"=CHISQ.DIST.RT(L{j},N{j})"),
                formula(fit_sheet, f"=CHISQ.INV.RT(Parametreler!$B$10,N{j})"),
                formula(fit_sheet, f'=IF(O{j}<Parametreler!$B$10,"REJECTED","NOT_REJECTED")'),
                float(summary["chi_square"]),
                float(summary["p_value"]),
                summary["decision"],
            ]
        )
    kare.auto_filter.ref = f"A3:N{bin_row - 1}"
    fit_sheet.auto_filter.ref = "A3:T23"
    add_bar(fit_sheet, "Ki-kare istatistiği | 20 aday", 12, 2, 4, 23, "V4", y_axis="χ²")
    add_bar(kare, "F04 sınıf O ve E örneği | ilk aday", 8, 3, 4, 19, "P4", y_axis="Sipariş")

    exp = new_sheet(
        wb,
        "Deney_LCG",
        "Referans tekrar | 4.000 gerçek Excel LCG durumu",
        "Deney akışı seed=1'den başlar; KS dizisinin 1.000'inci durumundan devam etmez.",
        ["global_index", "X_previous", "X_i", "U_i", "order_index", "slot", "Python X_i", "Durum"],
    )
    slots = ("arrival", "pre", "transit", "promised")
    for i in range(1, 4001):
        r = i + 3
        exp.append(
            [
                i,
                formula(exp, "=Parametreler!$B$8" if i == 1 else f"=C{r - 1}"),
                formula(exp, f"=MOD(Parametreler!$B$5*B{r}+Parametreler!$B$6,Parametreler!$B$7)"),
                formula(exp, f"=C{r}/Parametreler!$B$7"),
                (i + 3) // 4,
                slots[(i - 1) % 4],
                formula(exp, f"=Python_Referans!B{6012 + i}"),
                formula(exp, f'=IF(C{r}=G{r},"PASS","FAIL")'),
            ]
        )
    exp.append(["4.000 eşleşme", formula(exp, '=COUNTIF(H4:H4003,"PASS")')])
    exp.auto_filter.ref = "A3:H4003"

    convert = new_sheet(
        wb,
        "Donusum",
        "Ampirik ters dönüşüm | 1.000 ortak sipariş",
        "İlk geliş U tüketilir fakat gap=0; transit/vaat uniformları tüketilir, üçlü aynı ortak satırdan gelir.",
        [
            "order_index",
            "state_arrival",
            "state_pre",
            "state_transit",
            "state_promised",
            "u_arrival",
            "u_pre",
            "u_transit",
            "u_promised",
            "arrival_rank",
            "joint_rank",
            "sampled_gap_h",
            "gap_h",
            "arrival_h",
            "pre_base_h",
            "transit_base_h",
            "promised_h",
        ],
    )
    for i in range(1, 1001):
        r = i + 3
        e = 4 * (i - 1) + 4
        convert.append(
            [
                i,
                *[formula(convert, f"=Deney_LCG!C{e + k}") for k in range(4)],
                *[formula(convert, f"=Deney_LCG!D{e + k}") for k in range(4)],
                formula(
                    convert,
                    f"=INT((Parametreler!$B$15*B{r}+Parametreler!$B$7-1)/Parametreler!$B$7)",
                ),
                formula(
                    convert,
                    f"=INT((Parametreler!$B$16*C{r}+Parametreler!$B$7-1)/Parametreler!$B$7)",
                ),
                formula(convert, f"=INDEX(Gelis_Havuzu!$B$4:$B$76217,J{r})"),
                formula(convert, "=0" if i == 1 else f"=L{r}"),
                formula(convert, "=0" if i == 1 else f"=N{r - 1}+M{r}"),
                formula(convert, f"=INDEX(Ortak_Havuz!$B$4:$B$76218,K{r})"),
                formula(convert, f"=INDEX(Ortak_Havuz!$C$4:$C$76218,K{r})"),
                formula(convert, f"=INDEX(Ortak_Havuz!$D$4:$D$76218,K{r})"),
            ]
        )
    convert.append([])
    convert.append(["F06 sabit U örnekleri | yalnız yöntem gösterimi"])
    convert.append(["U", "arrival_rank", "joint_rank", "gap_h", "pre_h", "transit_h", "promised_h"])
    for i, item in enumerate(rows("outputs/tables/F06_fixed_uniform_examples.csv"), 1007):
        convert.append(
            [
                float(item["uniform"]),
                formula(convert, f"=ROUNDUP(Parametreler!$B$15*A{i},0)"),
                formula(convert, f"=ROUNDUP(Parametreler!$B$16*A{i},0)"),
                formula(convert, f"=INDEX(Gelis_Havuzu!$B$4:$B$76217,B{i})"),
                formula(convert, f"=INDEX(Ortak_Havuz!$B$4:$B$76218,C{i})"),
                formula(convert, f"=INDEX(Ortak_Havuz!$C$4:$C$76218,C{i})"),
                formula(convert, f"=INDEX(Ortak_Havuz!$D$4:$D$76218,C{i})"),
            ]
        )
    convert.auto_filter.ref = "A3:Q1003"

    sim_headers = [
        "repeat_id",
        "scenario_id",
        "sim_id",
        "order_index",
        "u_arrival",
        "u_pre",
        "u_transit",
        "u_promised",
        "gap_h",
        "arrival_h",
        "pre_base_h",
        "transit_base_h",
        "pre_h",
        "transit_h",
        "promised_h",
        "handoff_h",
        "delivery_h",
        "total_h",
        "due_h",
        "late_h",
        "on_time",
        "arrival_tick",
        "pre_tick",
        "transit_tick",
        "promised_tick",
        "handoff_tick",
        "delivery_tick",
        "due_tick",
    ]
    sim_sheets = {}
    for scenario_index, scenario in enumerate(("S0", "S1", "S2", "S3")):
        ws = new_sheet(
            wb,
            f"Sim_{scenario}",
            f"{scenario} | 1.000 siparişlik referans tekrar",
            "Mavi alanlar Donusum ve Parametreler'den hesaplanır; SLA tam sınırı tick ile karşılaştırılır.",
            sim_headers,
        )
        sim_sheets[scenario] = ws
        p = 21 + scenario_index
        for i in range(1, 1001):
            r = i + 3
            ws.append(
                [
                    formula(ws, "=Parametreler!$B$14"),
                    scenario,
                    formula(ws, f'="R00-O"&TEXT(D{r},"0000")'),
                    formula(ws, f"=Donusum!A{r}"),
                    *[
                        formula(ws, f"=Donusum!{c}{r}")
                        for c in ("F", "G", "H", "I", "M", "N", "O", "P")
                    ],
                    formula(ws, f"=K{r}*Parametreler!$B${p}"),
                    formula(ws, f"=L{r}*Parametreler!$C${p}"),
                    formula(ws, f"=Donusum!Q{r}"),
                    formula(ws, f"=Z{r}/Parametreler!$B$18"),
                    formula(ws, f"=AA{r}/Parametreler!$B$18"),
                    formula(ws, f"=Q{r}-J{r}"),
                    formula(ws, f"=AB{r}/Parametreler!$B$18"),
                    formula(ws, f"=MAX(0,AA{r}-AB{r})/Parametreler!$B$18"),
                    formula(ws, f"=IF(AA{r}<AB{r},1,0)"),
                    formula(ws, f"=ROUND(J{r}*Parametreler!$B$18,0)"),
                    formula(ws, f"=ROUND(K{r}*Parametreler!$B$17,0)*Parametreler!$D${p}"),
                    formula(ws, f"=ROUND(L{r}*Parametreler!$B$17,0)*Parametreler!$E${p}"),
                    formula(ws, f"=ROUND(O{r}*Parametreler!$B$17,0)*5"),
                    formula(ws, f"=V{r}+W{r}"),
                    formula(ws, f"=Z{r}+X{r}"),
                    formula(ws, f"=V{r}+Y{r}"),
                ]
            )
        ws.auto_filter.ref = "A3:AB1003"

    wip = new_sheet(
        wb,
        "WIP",
        "Olay zamanı ve yarı açık WIP",
        "Her senaryoda 3.000 ARRIVAL/HANDOFF/DELIVERY; SMALL tick sıralar, eşzamanlı net WIP COUNTIF ile hesaplanır.",
        [
            "scenario_id",
            "event_type",
            "sim_id",
            "source_tick",
            "sorted_tick",
            "next_tick",
            "active_WIP",
            "delta_h",
            "area_order_h",
        ],
    )
    for si, scenario in enumerate(("S0", "S1", "S2", "S3")):
        first = 4 + 3000 * si
        last = first + 2999
        for i in range(3000):
            r = first + i
            order_r = 4 + i // 3
            kind = ("ARRIVAL", "HANDOFF", "DELIVERY")[i % 3]
            time_col = ("V", "Z", "AA")[i % 3]
            next_tick = f"=E{r + 1}" if r < last else f"=E{r}"
            wip.append(
                [
                    scenario,
                    kind,
                    formula(wip, f"=Sim_{scenario}!C{order_r}"),
                    formula(wip, f"=Sim_{scenario}!{time_col}{order_r}"),
                    formula(wip, f"=SMALL($D${first}:$D${last},ROW()-{first - 1})"),
                    formula(wip, next_tick),
                    formula(
                        wip,
                        f'=COUNTIF(Sim_{scenario}!$V$4:$V$1003,"<="&E{r})-COUNTIF(Sim_{scenario}!$AA$4:$AA$1003,"<="&E{r})',
                    ),
                    formula(wip, f"=(F{r}-E{r})/Parametreler!$B$18"),
                    formula(wip, f"=G{r}*H{r}"),
                ]
            )
    wip.append([])
    wip.append(
        [
            "Senaryo",
            "T h",
            "WIP alanı",
            "SUM(total_h)",
            "Fark",
            "Ortalama WIP",
            "Maksimum WIP",
            "Son WIP",
        ]
    )
    wip_summary_start = 12006
    for si, scenario in enumerate(("S0", "S1", "S2", "S3")):
        r = wip_summary_start + si
        first = 4 + 3000 * si
        last = first + 2999
        wip.append(
            [
                scenario,
                formula(wip, f"=E{last}/Parametreler!$B$18"),
                formula(wip, f"=SUM(I{first}:I{last})"),
                formula(wip, f"=SUM(Sim_{scenario}!R4:R1003)"),
                formula(wip, f"=C{r}-D{r}"),
                formula(wip, f'=IF(B{r}=0,"NA",C{r}/B{r})'),
                formula(wip, f"=MAX(G{first}:G{last})"),
                formula(wip, f"=G{last}"),
            ]
        )
    wip.auto_filter.ref = "A3:I12003"
    chart = LineChart()
    chart.title = "S0 WIP | yarı açık olay sınırı"
    chart.y_axis.title = "Aktif sipariş"
    chart.x_axis.title = "Tick (0,2 s)"
    chart.add_data(Reference(wip, min_col=7, min_row=3, max_row=3003), titles_from_data=True)
    chart.set_categories(Reference(wip, min_col=5, min_row=4, max_row=3003))
    chart.width, chart.height = 18, 9
    wip.add_chart(chart, "K4")

    kpi_names = [
        "orders_expected",
        "orders_arrived",
        "orders_handed_off",
        "orders_delivered",
        "outstanding_orders",
        "mean_pre_h",
        "mean_transit_h",
        "mean_total_h",
        "median_total_h",
        "p90_total_h",
        "p95_total_h",
        "p99_total_h",
        "maximum_total_h",
        "mean_promised_h",
        "mean_late_h",
        "mean_late_among_late_orders_h",
        "on_time_count",
        "late_order_count",
        "positive_lateness_count",
        "on_time_rate",
        "late_order_rate",
        "end_time_h",
        "wip_area_order_hours",
        "mean_wip",
        "max_wip",
        "final_wip",
        "throughput_orders_per_hour",
    ]
    kpi = new_sheet(
        wb,
        "KPI",
        "Dört senaryo | Excel referans tekrar KPI",
        "1.000 sipariş/senaryo Excel formülü; 30.000 siparişlik Python genel sonuçları aşağıda ayrı gösterilir.",
        ["scenario_id", *kpi_names],
    )
    for si, scenario in enumerate(("S0", "S1", "S2", "S3")):
        r = si + 4
        s = f"Sim_{scenario}"
        wr = wip_summary_start + si
        vals = [
            "=Parametreler!$B$11",
            f"=COUNT({s}!D4:D1003)",
            f"=COUNT({s}!P4:P1003)",
            f"=COUNT({s}!Q4:Q1003)",
            f"=B{r}-E{r}",
            f"=AVERAGE({s}!M4:M1003)",
            f"=AVERAGE({s}!N4:N1003)",
            f"=AVERAGE({s}!R4:R1003)",
            f"=MEDIAN({s}!R4:R1003)",
            f"=PERCENTILE.INC({s}!R4:R1003,0.9)",
            f"=PERCENTILE.INC({s}!R4:R1003,0.95)",
            f"=PERCENTILE.INC({s}!R4:R1003,0.99)",
            f"=MAX({s}!R4:R1003)",
            f"=AVERAGE({s}!O4:O1003)",
            f"=AVERAGE({s}!T4:T1003)",
            f'=IF(COUNTIF({s}!U4:U1003,0)=0,"NA",AVERAGEIF({s}!U4:U1003,0,{s}!T4:T1003))',
            f"=COUNTIF({s}!U4:U1003,1)",
            f"=COUNTIF({s}!U4:U1003,0)",
            f'=COUNTIF({s}!T4:T1003,">0")',
            f"=R{r}/E{r}",
            f"=S{r}/E{r}",
            f"=WIP!B{wr}",
            f"=WIP!C{wr}",
            f"=WIP!F{wr}",
            f"=WIP!G{wr}",
            f"=WIP!H{wr}",
            f'=IF(W{r}=0,"NA",E{r}/W{r})',
        ]
        kpi.append([scenario, *[formula(kpi, x) for x in vals]])
    kpi.append([])
    kpi.append(
        ["Python genel: 30 tekrar × 1.000 sipariş; Excel referans KPI ile aynı örneklem değildir"]
    )
    kpi.append(["Senaryo", "N", "ortalama toplam h", "ortalama geç h", "zamanında sayı", "oran"])
    for rec in rows("outputs/tables/F07_scenario_summary.csv"):
        kpi.append(
            [
                rec["scenario_id"],
                int(rec["order_count"]),
                float(rec["mean_total_h_pooled_orders"]),
                float(rec["mean_late_h_pooled_orders"]),
                int(rec["on_time_count"]),
                float(rec["on_time_rate_pooled_orders"]),
            ]
        )
    for col, title, anchor in (
        (9, "Ortalama teslim süresi | referans h", "A17"),
        (16, "Ortalama gecikme | referans h", "J17"),
        (21, "Zamanında oran | referans", "A36"),
    ):
        add_bar(kpi, title, col, 1, 4, 7, anchor)

    repeat_headers = list(replication[0])
    rep = new_sheet(
        wb,
        "Tekrarlar",
        "120 Python koşusu | Excel güven aralığı altyapısı",
        "Kaynak satırlar F07 Python; CI Excel'de t kritik ve örnek SD ile, eşleştirilmiş farklar repeat_id üzerinden.",
        repeat_headers + ["Δ total vs S0", "Δ late vs S0", "Δ on_time vs S0", "Δ WIP vs S0"],
    )
    for i, record in enumerate(replication):
        r = 4 + i
        si = i // 30
        base = 4 + i % 30
        values = [
            source(rep, number(v) if k != "scenario_id" else v, reference=True)
            for k, v in record.items()
        ]
        for metric in ("mean_total_h", "mean_late_h", "on_time_rate", "mean_wip"):
            col = repeat_headers.index(metric) + 1
            from openpyxl.utils import get_column_letter

            letter = get_column_letter(col)
            values.append(formula(rep, f"={letter}{r}-{letter}{base}" if si else "=0"))
        rep.append(values)
    rep.append([])
    rep.append(
        [
            "Senaryo",
            "Ölçüt",
            "R",
            "Ortalama",
            "SD",
            "SE",
            "t kritik",
            "yarı genişlik",
            "CI alt",
            "CI üst",
            "Yorum",
        ]
    )
    metric_cols = {
        "mean_total_h": "J",
        "mean_late_h": "Q",
        "on_time_rate": "V",
        "mean_wip": "Z",
        "paired_total_h": "AD",
        "paired_late_h": "AE",
        "paired_on_time": "AF",
        "paired_wip": "AG",
    }
    for si, scenario in enumerate(("S0", "S1", "S2", "S3")):
        first = 4 + 30 * si
        last = first + 29
        for metric, col in metric_cols.items():
            r = 126 + 8 * si + list(metric_cols).index(metric)
            rng = f"{col}{first}:{col}{last}"
            rep.append(
                [
                    scenario,
                    metric,
                    formula(rep, f"=COUNT({rng})"),
                    formula(rep, f"=AVERAGE({rng})"),
                    formula(rep, f"=STDEV.S({rng})"),
                    formula(rep, f"=E{r}/SQRT(C{r})"),
                    formula(rep, f"=T.INV.2T(Parametreler!$B$10,C{r}-1)"),
                    formula(rep, f"=F{r}*G{r}"),
                    formula(rep, f"=D{r}-H{r}"),
                    formula(rep, f"=D{r}+H{r}"),
                    "Ön CI; F10 held-out doğrulaması değildir",
                ]
            )
    rep.auto_filter.ref = "A3:AG123"
    add_bar(rep, "%95 CI | tekrar ortalama toplam saat", 4, 1, 126, 149, "AI4")

    fixture = new_sheet(
        wb,
        "Fixture",
        "Sentetik üç sipariş ve sınır örnekleri",
        "Bu sayfa gerçek Olist verisi değildir. Tam sınırda on_time=0 ve late_h=0.",
        [
            "id",
            "arrival_h",
            "pre_h",
            "transit_h",
            "promised_h",
            "handoff_h",
            "delivery_h",
            "total_h",
            "due_h",
            "late_h",
            "on_time",
            "arrival_tick",
            "delivery_tick",
            "due_tick",
        ],
    )
    for i, vals in enumerate(((1, 0, 2, 3, 6), (2, 1, 4, 2, 5), (3, 3, 1, 1, 2)), 4):
        fixture.append(
            [
                *vals,
                formula(fixture, f"=B{i}+C{i}"),
                formula(fixture, f"=F{i}+D{i}"),
                formula(fixture, f"=G{i}-B{i}"),
                formula(fixture, f"=B{i}+E{i}"),
                formula(fixture, f"=MAX(0,M{i}-N{i})/Parametreler!$B$18"),
                formula(fixture, f"=IF(M{i}<N{i},1,0)"),
                formula(fixture, f"=B{i}*Parametreler!$B$18"),
                formula(fixture, f"=G{i}*Parametreler!$B$18"),
                formula(fixture, f"=I{i}*Parametreler!$B$18"),
            ]
        )
    fixture.append([])
    fixture.append(["mean total", formula(fixture, "=AVERAGE(H4:H6)")])
    fixture.append(["mean late", formula(fixture, "=AVERAGE(J4:J6)")])
    fixture.append(["late-only mean", formula(fixture, "=AVERAGEIF(K4:K6,0,J4:J6)")])
    fixture.append(["on_time rate", formula(fixture, "=AVERAGE(K4:K6)")])
    fixture.append(["WIP area", formula(fixture, "=SUM(H4:H6)")])
    fixture.append(["T", formula(fixture, "=MAX(G4:G6)")])
    fixture.append(["mean WIP", formula(fixture, "=B12/B13")])
    fixture.append(
        [
            "max WIP",
            formula(
                fixture,
                '=MAX(COUNTIFS(L4:L6,"<=0",M4:M6,">0"),COUNTIFS(L4:L6,"<=18000",M4:M6,">18000"),COUNTIFS(L4:L6,"<=54000",M4:M6,">54000"))',
            ),
        ]
    )
    fixture.append([])
    fixture.append(["Sınır", "delivery_tick", "due_tick", "on_time", "late_h", "Açıklama"])
    boundary = [
        ("hemen önce", 17999, 18000),
        ("tam sınır", 18000, 18000),
        ("hemen sonra", 18001, 18000),
        ("sıfır süre/T=0", 0, 0),
    ]
    for r, (label, delivery, due) in enumerate(boundary, 18):
        fixture.append(
            [
                label,
                delivery,
                due,
                formula(fixture, f"=IF(B{r}<C{r},1,0)"),
                formula(fixture, f"=MAX(0,B{r}-C{r})/Parametreler!$B$18"),
            ]
        )

    checks = new_sheet(
        wb,
        "Dogrulama",
        "Excel–Python sipariş karşılaştırması",
        "4.000 siparişte tüm 21 zorunlu alan denetlenir; saat toleransı MAX(1e-6,1e-9×|referans|).",
        [
            "kontrol",
            "senaryo",
            "sim_id",
            "Excel total_h",
            "Python total_h",
            "abs fark",
            "bağıl fark",
            "tolerans",
            "PASS/FAIL",
            "açıklama",
        ],
    )
    numeric_cols = ("E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T")
    exact_cols = ("A", "B", "C", "D", "U")
    for si, scenario in enumerate(("S0", "S1", "S2", "S3")):
        for i in range(1000):
            r = 4 + 1000 * si + i
            sr = 4 + i
            pr = r
            parts = [f"Sim_{scenario}!{col}{sr}=Python_Referans!{col}{pr}" for col in exact_cols]
            parts += [
                f"ABS(Sim_{scenario}!{col}{sr}-Python_Referans!{col}{pr})<=MAX(1E-6,1E-9*ABS(Python_Referans!{col}{pr}))"
                for col in numeric_cols
            ]
            checks.append(
                [
                    "21 alan",
                    scenario,
                    formula(checks, f"=Sim_{scenario}!C{sr}"),
                    formula(checks, f"=Sim_{scenario}!R{sr}"),
                    formula(checks, f"=Python_Referans!R{pr}"),
                    formula(checks, f"=ABS(D{r}-E{r})"),
                    formula(checks, f'=IF(E{r}=0,"NA",F{r}/ABS(E{r}))'),
                    formula(checks, f"=MAX(1E-6,1E-9*ABS(E{r}))"),
                    formula(checks, f'=IF(AND({",".join(parts)}),"PASS","FAIL")'),
                    "ID/sayaç/bayrak kesin; 16 saat/uniform alanı toleranslı",
                ]
            )
    checks.append([])
    checks.append(["Kontrol", "Excel sonuç", "Beklenen", "Durum"])
    checks.append(
        [
            "4.000 sipariş",
            formula(checks, '=COUNTIF(I4:I4003,"PASS")'),
            4000,
            formula(checks, '=IF(B4006=C4006,"PASS","FAIL")'),
        ]
    )
    checks.append(
        [
            "1.000 LCG",
            formula(checks, '=COUNTIF(LCG!I4:I1003,"PASS")'),
            1000,
            formula(checks, '=IF(B4007=C4007,"PASS","FAIL")'),
        ]
    )
    checks.append(
        [
            "4.000 deney LCG",
            formula(checks, '=COUNTIF(Deney_LCG!H4:H4003,"PASS")'),
            4000,
            formula(checks, '=IF(B4008=C4008,"PASS","FAIL")'),
        ]
    )
    checks.append(
        [
            "1.000 KS",
            formula(checks, '=COUNTIF(KS!J4:J1003,"PASS")'),
            1000,
            formula(checks, '=IF(B4009=C4009,"PASS","FAIL")'),
        ]
    )
    checks.append(
        [
            "20 χ² kararı",
            formula(checks, '=COUNTIF(Dagilim_Kare!Q4:Q23,"REJECTED")'),
            20,
            formula(checks, '=IF(B4010=C4010,"PASS","FAIL")'),
        ]
    )
    checks.append(
        [
            "fixture total",
            formula(checks, "=Fixture!B8"),
            13 / 3,
            formula(checks, '=IF(ABS(B4011-C4011)<1E-12,"PASS","FAIL")'),
        ]
    )
    checks.auto_filter.ref = "A3:J4003"

    target = target or ROOT / "excel/Urun_Teslimat_Simulasyonu.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(target)
    return target


def main() -> int:
    """CLI entry point: create formulas only, leaving calculation to Excel."""
    path = build()
    print(f"F08 workbook built: {path.relative_to(ROOT)} ({path.stat().st_size} bytes).")
    print("Formulas have no cached results until real Excel recalculation and save.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
