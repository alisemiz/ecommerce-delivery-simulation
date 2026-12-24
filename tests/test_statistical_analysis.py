"""Independent mathematical and partition checks for F03."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from delivery_sim.statistical_analysis import (
    EXPECTED_SHA,
    acf,
    calendar_counts,
    correlations,
    describe,
    ecdf,
    histogram,
    read_training,
    sha256,
    write_json,
)


def test_descriptive_moments_percentiles_and_missing():
    d = describe([0, 1, 2, 3, np.nan])
    assert (d["total_count"], d["valid_count"], d["missing_count"]) == (5, 4, 1)
    assert (d["zero_count"], d["positive_count"], d["zero_rate"]) == (1, 3, .25)
    assert d["mean"] == d["median"] == 1.5
    assert d["sample_variance"] == pytest.approx(5 / 3)
    assert d["sample_std"] == pytest.approx(np.sqrt(5 / 3))
    assert (d["q1"], d["q3"], d["p90"]) == pytest.approx((.75, 2.25, 2.7))


def test_undefined_moments_and_coefficient():
    assert describe([])["mean"] is None
    assert describe([1])["sample_std"] is None
    assert describe([1, 1, 1, 1])["skewness"] is None
    assert describe([-1, 1])["coefficient_of_variation"] is None


def test_histogram_fd_fallback_and_normalization():
    table, policy = histogram(np.arange(100, dtype=float))
    assert policy["method"].startswith("freedman_diaconis")
    assert table.frequency.sum() == 100
    assert np.sum(table.density * (table.bin_upper - table.bin_lower)) == pytest.approx(1)
    constant, policy = histogram([2, 2, 2])
    assert policy["method"] == "deterministic_constant"
    assert constant.frequency.iloc[0] == 3
    fallback, policy = histogram([0] * 99 + [1])
    assert policy["method"] == "sturges_fallback"
    assert fallback.frequency.sum() == 100


def test_ecdf_step_repeats_zero_and_endpoints():
    e = ecdf([0, 0, 2, 4])
    assert e.observed_value.tolist() == [0, 2, 4]
    assert e.frequency.tolist() == [2, 1, 1]
    assert e.ecdf.tolist() == [.5, .75, 1]
    assert e.ecdf.is_monotonic_increasing
    assert e.ecdf.between(0, 1).all()


def test_correlations_positive_negative_pair_count_and_constant():
    x = np.arange(5, dtype=float)
    frame = pd.DataFrame({"pre_carrier_h": x, "transit_h": x[::-1],
                          "promised_h": x + 1})
    frame.loc[4, "transit_h"] = np.nan
    result = correlations(frame)
    assert result.loc[0, "paired_n"] == 4
    assert result.loc[0, "spearman_rho"] == pytest.approx(-1)
    assert result.loc[1, "spearman_rho"] == pytest.approx(1)
    frame["transit_h"] = 1
    assert correlations(frame).loc[0, "spearman_rho"] is None


def test_acf_matches_hand_calculation_and_constant():
    x = np.array([1., 2., 3., 4.])
    centered = x - 2.5
    expected = np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered)
    assert acf(x, [1]).acf.iloc[0] == pytest.approx(expected)
    assert pd.isna(acf([2, 2, 2], [1]).acf.iloc[0])


def test_calendar_zero_bins_and_partial_exposure():
    times = pd.Series(pd.to_datetime(["2020-01-01 12:30", "2020-01-03 00:30"]))
    daily = calendar_counts(times, "D")
    hourly = calendar_counts(times, "h")
    assert daily["count"].tolist() == [1, 0, 1]
    assert len(hourly) == 37 and int(hourly["count"].sum()) == 2
    assert daily.exposure_hours.iloc[0] == pytest.approx(11.5)
    assert daily.exposure_hours.iloc[-1] == pytest.approx(.5)
    assert not daily.is_full_period.iloc[0]


def test_training_rejects_wrong_hash_and_outside_partition(tmp_path):
    root = tmp_path
    path = root / "data/processed/orders_train.csv"
    path.parent.mkdir(parents=True)
    path.write_text("split,interarrival_h\nvalidation,\n", encoding="utf-8")
    manifest = root / "data/metadata/processed_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"files": [{"relative_path": "data/processed/orders_train.csv",
                                               "sha256": EXPECTED_SHA, "file_size_bytes": 1}]}))
    with pytest.raises(ValueError, match="hash/boyut"):
        read_training(root)


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1] / "data/processed/orders_train.csv"
    ).is_file(),
    reason="Özel gerçek veri/üretilmiş kanıt gerekli",
)
def test_actual_input_remains_immutable_and_valid():
    root = Path(__file__).resolve().parents[1]
    path = root / "data/processed/orders_train.csv"
    before = sha256(path)
    frame = read_training(root)
    assert len(frame) == 76215 and frame.interarrival_h.count() == 76214
    assert before == sha256(path) == EXPECTED_SHA


def test_deterministic_numeric_tables_and_finite_json(tmp_path):
    a, _ = histogram([0, 1, 2, 3, 4])
    b, _ = histogram([0, 1, 2, 3, 4])
    pd.testing.assert_frame_equal(a, b)
    path = tmp_path / "summary.json"
    write_json(path, {"undefined": describe([])["skewness"]})
    assert "NaN" not in path.read_text() and "Infinity" not in path.read_text()
    assert json.loads(path.read_text())["undefined"] is None
