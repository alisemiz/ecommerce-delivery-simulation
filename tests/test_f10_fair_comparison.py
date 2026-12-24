"""Test the fixed F10 comparison diagnostics on small synthetic histories."""

import numpy as np
import pandas as pd
import pytest

from scripts.run_f10_fair_comparison import interval, measures, schedule, target


def test_calendars_share_count_and_origin():
    history = pd.DataFrame({"purchase_timestamp": pd.to_datetime(
        ["2018-01-01", "2018-01-01 00:00:10", "2018-01-01 00:00:30"], format="mixed")})
    start, end = pd.Timestamp("2018-04-01"), pd.Timestamp("2018-04-02")
    generated, bounded = schedule(history, start, end, 5, 2, 2200000)
    assert len(generated) == len(bounded) == 10
    assert (generated.iloc[[0, 5]] == start).all()
    assert (bounded.iloc[[0, 5]] == start).all()
    assert (bounded.iloc[[4, 9]] == end-pd.Timedelta(seconds=1)).all()
    assert bounded.is_monotonic_increasing is False
    assert (bounded < end).all()


def test_zero_gap_history_cannot_be_rescaled():
    history = pd.DataFrame({"purchase_timestamp": pd.to_datetime(["2018-01-01"]*3)})
    with pytest.raises(ValueError, match="zero-duration"):
        schedule(history, pd.Timestamp("2018-04-01"), pd.Timestamp("2018-04-02"), 3, 2, 0)


def test_calendar_replay_is_deterministic():
    history = pd.DataFrame({"purchase_timestamp": pd.to_datetime(
        ["2018-01-01", "2018-01-02", "2018-01-04"])})
    args = (history, pd.Timestamp("2018-04-01"), pd.Timestamp("2018-05-01"), 10, 2, 2200000)
    a, b = schedule(*args)
    c, d = schedule(*args)
    pd.testing.assert_series_equal(a, c)
    pd.testing.assert_series_equal(b, d)


def test_metrics_use_strict_sla_and_percentage_points():
    values = np.array([[1., 2., 3.], [1., 1., 3.], [2., 2., 3.]])
    result = target(values)
    assert result["on_time_rate"] == pytest.approx(100/3)
    assert result["mean_late_h"] == pytest.approx(1/3)
    assert measures(values, values)["ecdf_d"] == 0


def test_paired_interval_preserves_zero_and_direction():
    assert interval([0, 0, 0]) == (0, 0, 0, 0)
    mean, sd, low, high = interval([1, 2, 3])
    assert mean == 2
    assert sd == 1
    assert low < mean < high
