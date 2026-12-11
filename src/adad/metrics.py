"""Point-wise, point-adjusted, and event-level metrics.

Point-adjust F1 marks an entire true anomaly segment as detected if any point in it fires.
It inflates scores substantially, so it is reported next to event-level metrics, not instead of them.
"""
from __future__ import annotations

import numpy as np


def segments(y) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs for each run of 1s."""
    y = np.asarray(y).astype(int)
    d = np.diff(np.concatenate([[0], y, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def point_prf(y, p) -> tuple[float, float, float]:
    y = np.asarray(y).astype(bool)
    p = np.asarray(p).astype(bool)
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def point_adjust(y, p) -> np.ndarray:
    p = np.asarray(p).astype(int)
    adjusted = p.copy()
    for s, e in segments(y):
        if p[s:e + 1].any():
            adjusted[s:e + 1] = 1
    return adjusted


def contaminated_mask(y, window: int) -> np.ndarray:
    """Points whose scoring window overlaps a labeled anomaly.

    A window scored at point t covers the `window` samples ending at t, so an anomaly at [s, e]
    affects every point in [s, e + window). Alarms there are expected behavior of a window
    detector, not false alarms, and clean-point rates must exclude them.
    """
    y = np.asarray(y).astype(bool)
    out = np.zeros(len(y), dtype=bool)
    for s, e in segments(y):
        out[s:min(len(y), e + window)] = True
    return out


def event_metrics(y, p, points_per_day: float | None = None, window: int = 1) -> dict:
    """Event-level detection metrics.

    event_recall      fraction of true anomaly events with at least one alarm inside them
    event_precision   fraction of alarm segments that overlap a true event
    mean_delay        mean points from event onset to first alarm, over detected events
    fa_per_day        false-alarm segments per day (per 1,000 points if sampling rate is unknown)
    window            scoring window length; alarms within `window` after an anomaly are not false alarms
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    events = segments(y)
    alarms = segments(p)

    delays, detected = [], 0
    for s, e in events:
        hit = np.flatnonzero(p[s:e + 1])
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))

    tp_alarms = sum(1 for s, e in alarms if y[s:e + 1].any())
    # False alarms are alarm points outside true events, counted as segments. Counting whole
    # alarm segments would hide a storm that runs across an event.
    clean = ~contaminated_mask(y, window)
    fa = len(segments(p.astype(bool) & clean))
    n = len(y)
    if points_per_day:
        fa_per_day = fa / (n / points_per_day)
    else:
        fa_per_day = float("nan")

    return {
        "n_events": len(events),
        "n_alarm_segments": len(alarms),
        "event_recall": detected / len(events) if events else float("nan"),
        "event_precision": tp_alarms / len(alarms) if alarms else float("nan"),
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "median_delay": float(np.median(delays)) if delays else float("nan"),
        "false_alarm_segments": fa,
        "fa_per_day": fa_per_day,
        "fa_per_1k_points": fa / n * 1000 if n else float("nan"),
        "alarm_rate": float(p.mean()),
    }


def best_f1_threshold(y, s, n_grid: int = 200) -> tuple[float, float]:
    """Oracle upper bound: the best point-F1 over a threshold grid, chosen with test labels.
    Report it as a reference only. Never use it for model selection or as a result."""
    s = np.asarray(s)
    best_f1, best_t = 0.0, float("nan")
    for t in np.unique(np.quantile(s, np.linspace(0.5, 0.9999, n_grid))):
        _, _, f1 = point_prf(y, s > t)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_f1, best_t
