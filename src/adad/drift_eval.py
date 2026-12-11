"""Shared evaluation for drift scenarios. Works with any boolean alarm array, so static, naive,
and adaptive detectors are scored the same way."""
from __future__ import annotations

import numpy as np

from .metrics import contaminated_mask, segments
from .synth import ANOMALY_KINDS


def analyze_alarms(series, alarm: np.ndarray, window: int, recovery_rate: float = 0.05,
                   recovery_span: int = 500) -> dict:
    T = len(alarm)
    idx = np.arange(T)
    anom, phase = series.anomaly_labels, series.drift_phase
    ctx = contaminated_mask(anom, window)
    alarm = np.asarray(alarm, dtype=bool)
    onset = min((d.onset for d in series.drift_specs), default=None)
    post = idx >= series.train_end

    fa_segs = [(a, b) for a, b in segments(alarm & ~ctx) if a >= series.train_end]
    first_fa = next((a for a, _ in fa_segs if onset is not None and a >= onset), None)

    clean = ~ctx & post
    clean_pre = (phase == 0) & clean
    clean_settled = (phase == 2) & ~ctx
    row = {
        "clean_pre_alarm_rate": float(alarm[clean_pre].mean()) if clean_pre.any() else np.nan,
        "clean_settled_alarm_rate": float(alarm[clean_settled].mean()) if clean_settled.any() else np.nan,
        "fa_segments": len(fa_segs),
        "first_fa_after_onset": (first_fa - onset) if first_fa is not None else np.nan,
    }

    # Recovery from an alarm storm: the storm starts at the first point after onset where the
    # clean alarm rate over `recovery_span` clean points exceeds 0.5. Recovery is the time from there
    # to the first point where that rate falls below `recovery_rate`. NaN means there was no storm,
    # or the storm never ended.
    row["recovery_after_onset"] = np.nan
    row["storm_started"] = False
    if onset is not None:
        a_c = np.cumsum((alarm & clean).astype(float))
        c_c = np.cumsum(clean.astype(float))

        def rate_at(t):
            na = a_c[t + recovery_span - 1] - (a_c[t - 1] if t else 0.0)
            nc = c_c[t + recovery_span - 1] - (c_c[t - 1] if t else 0.0)
            return na / nc if nc >= recovery_span / 2 else np.nan

        storm = None
        for t in range(onset, T - recovery_span, 10):
            if rate_at(t) > 0.5:
                storm = t
                break
        if storm is not None:
            row["storm_started"] = True
            for t in range(storm, T - recovery_span, 10):
                r = rate_at(t)
                if r == r and r < recovery_rate:
                    row["recovery_after_onset"] = t - storm
                    break

    missed = []
    for k in ANOMALY_KINDS:
        evs = [e for e in series.anomaly_events if e["kind"] == k]
        hit = sum(1 for e in evs if alarm[e["start"]:e["end"] + 1].any())
        row[f"recall_{k}"] = hit / len(evs) if evs else np.nan
    for e in series.anomaly_events:
        if e["start"] >= series.train_end and not alarm[e["start"]:e["end"] + 1].any():
            missed.append(f"{e['kind']}@{e['start']}")
    row["missed_events"] = ", ".join(missed) if missed else "none"
    return row


def poisoning_rate(used_t, anomaly_ctx: np.ndarray, train_end: int) -> float:
    """Fraction of update uses (windows entering an SGD batch) that overlap a labeled anomaly.
    Calibration windows are tagged -1 and count as normal."""
    tags = np.asarray([t for t in used_t if t >= train_end], dtype=int)
    if tags.size == 0:
        return np.nan
    return float(anomaly_ctx[tags].mean())
