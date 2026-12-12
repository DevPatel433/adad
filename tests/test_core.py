import numpy as np

from adad.loaders import Series
from adad.metrics import (best_f1_threshold, contaminated_mask, event_metrics, point_adjust, point_prf,
                           segments)
from adad.preprocess import StandardScaler
from adad.windowing import iter_window_batches, window_scores_to_points, window_view


def test_segments_inclusive():
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    assert segments(y) == [(1, 2), (5, 5), (7, 9)]


def test_segments_empty():
    assert segments(np.zeros(5, dtype=int)) == []


def test_window_shapes_and_alignment():
    x = np.arange(20, dtype=float).reshape(10, 2)
    v = window_view(x, 4)
    assert v.shape == (7, 2, 4)
    # window 0 covers rows 0..3, so v[0, 0] = channel 0 at rows 0..3
    assert np.array_equal(v[0, 0], x[0:4, 0])
    _, batch = next(iter_window_batches(x, 4, batch_size=3))
    assert batch.shape == (3, 4, 2)
    pts = window_scores_to_points(np.ones(7), 4, 10)
    assert np.isnan(pts[:3]).all() and not np.isnan(pts[3:]).any()


def test_scaler_uses_only_fit_split():
    fit = np.array([[0.0], [2.0]])
    later = np.array([[100.0]])
    sc = StandardScaler().fit(fit)
    assert sc.mean_[0] == 1.0  # not affected by 'later'
    assert sc.transform(later)[0, 0] > 0


def test_scaler_constant_channel_is_safe():
    sc = StandardScaler().fit(np.ones((5, 1)))
    assert np.isfinite(sc.transform(np.ones((3, 1)))).all()


def test_point_adjust_fills_whole_segment():
    y = np.array([0, 1, 1, 1, 0, 0])
    p = np.array([0, 0, 1, 0, 0, 0])
    assert point_adjust(y, p).tolist() == [0, 1, 1, 1, 0, 0]
    _, _, raw = point_prf(y, p)
    _, _, adj = point_prf(y, point_adjust(y, p))
    assert adj > raw


def test_event_metrics_delay_and_false_alarm():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0])  # hit at offset 1, one false alarm at index 6
    m = event_metrics(y, p)
    assert m["event_recall"] == 1.0
    assert m["mean_delay"] == 1.0
    assert m["false_alarm_segments"] == 1
    assert m["n_alarm_segments"] == 2


def test_event_metrics_miss():
    y = np.array([0, 1, 1, 0])
    p = np.zeros(4, dtype=int)
    m = event_metrics(y, p)
    assert m["event_recall"] == 0.0
    assert np.isnan(m["mean_delay"])


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.15, 0.9, 0.95, 0.05])
    f1, _ = best_f1_threshold(y, s)
    assert f1 == 1.0


def test_series_rejects_bad_split():
    try:
        Series("x", "T", np.zeros((5, 1)), np.zeros(5, dtype=int), train_end=0)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError")


def test_contaminated_mask_extends_forward_by_window():
    y = np.zeros(20, dtype=int)
    y[5:7] = 1  # event at [5, 6]
    m = contaminated_mask(y, window=4)
    assert m[5:10].all() and not m[4] and not m[10]


def test_alarm_inside_window_after_event_is_not_false_alarm():
    y = np.zeros(30, dtype=int)
    y[5:7] = 1
    p = np.zeros(30, dtype=int)
    p[5] = 1
    p[9] = 1   # still inside the 8-step scoring window of the event: expected, not a false alarm
    p[25] = 1  # genuinely clean: a false alarm
    m = event_metrics(y, p, window=8)
    assert m["false_alarm_segments"] == 1
    m_raw = event_metrics(y, p, window=1)
    assert m_raw["false_alarm_segments"] == 2
