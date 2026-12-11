"""Phase 5 evaluation: the four arms, one shared metric function, and bootstrap / Wilcoxon helpers.

Every arm returns the same RunResult (alarm per sample, update events with the window endpoints that
entered training, and confirmation times). run_metrics() computes all metrics from that, so no arm
gets special treatment.

Conventions
  window            64 samples. One scored window per sample, so window index = sample index.
  sampling          1 sample = 1 minute (PPD = 1440 per day). Synthetic data has no real duration.
  poisoning_rate    distinct anomalous windows that entered any training batch, divided by all
                    anomalous windows in the test region.
  recovery_windows  samples from drift onset until the clean false-alarm rate (300-point rolling)
                    falls back to max(2 x pre-drift baseline, 0.02), counted from the first point
                    after onset where it was above that level. 0 means the drift never disturbed the
                    alarm rate. NaN means it was disturbed and never came back (censored).
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import wilcoxon

from .adaptive import AdaptiveConfig, AdaptiveDetector, AdaptiveQuantileThreshold
from .linear import PCAReconScorer
from .linear_ae import LinearAE
from .metrics import contaminated_mask, event_metrics, segments
from .preprocess import StandardScaler
from .streaming import RingWindow
from .synth import AnomalySpec, DriftSpec, SynthConfig, generate, make_scenario
from .windowing import window_view

W = 64
RANK = 8
FIT_FRAC = 0.5
Q = 0.99
PPD = 1440.0
PERIOD = 2000
TAIL = 4000
FA_SPAN = 300
STEADY_SPAN = 3000

ADAPTIVE_VARIANTS = {
    "adaptive": {},
    "no_gate": dict(use_quarantine=False),
    "no_drift": dict(use_drift_confirm=False),
    "K2": dict(persistence=2),
    "K8": dict(persistence=8),
    "K16": dict(persistence=16),
}
ARMS = ["static", "periodic", "periodic_oracle"] + list(ADAPTIVE_VARIANTS)
SCENARIOS_P5 = ["control", "gradual_trend", "seasonal_shift", "abrupt_step", "dense_gradual"]


def dense_series(seed: int, T: int = 20000, train_end: int = 6000):
    """Gradual trend with about six times the default anomaly density. Anomaly kinds and gaps are random."""
    rng = np.random.default_rng(1000 + seed)
    kinds = [("spike", 2, 5.0), ("contextual", 80, 5.0), ("burst", 100, 2.5), ("stuck", 120, 5.0)]
    anomalies, cursor = [], train_end + 300
    while cursor < T - 400:
        k, dur, mag = kinds[int(rng.integers(len(kinds)))]
        chans = (int(rng.integers(3)),) if k == "stuck" else None
        anomalies.append(AnomalySpec(k, cursor, dur, mag, chans))
        cursor += dur + 10 + int(rng.integers(60, 240))
    cfg = SynthConfig(T=T, train_end=train_end, seed=seed,
                      drifts=(DriftSpec("trend", onset=8000, duration=4000, magnitude=3.0),),
                      anomalies=tuple(anomalies), name="dense_gradual")
    return generate(cfg)


def scenario_series(name: str, seed: int):
    return dense_series(seed) if name == "dense_gradual" else make_scenario(name, seed=seed)


@dataclass
class RunResult:
    method: str
    alarm: np.ndarray                 # (T,) bool, meaningful from train_end onward
    updates: list = field(default_factory=list)   # [(time, tags array)] windows that entered training
    confirms: list = field(default_factory=list)  # times of confirmed regime changes


def _labels(series) -> np.ndarray:
    """Point labels for both synthetic series (anomaly_labels) and real Series (labels)."""
    return series.anomaly_labels if hasattr(series, "anomaly_labels") else series.labels


def prepare(series):
    fit_end = int(series.train_end * FIT_FRAC)
    scaler = StandardScaler().fit(series.values[:fit_end])
    x = scaler.transform(series.values).astype(np.float32)
    pca = PCAReconScorer(W, RANK, seed=0).fit(x[:fit_end])
    return fit_end, scaler, x, pca


def run_static(series, prep) -> RunResult:
    fit_end, _, x, pca = prep
    s = pca.score(x)
    cal = s[fit_end:series.train_end]
    thr = np.quantile(cal[~np.isnan(cal)], Q)
    return RunResult("static", np.nan_to_num(s, nan=-np.inf) > thr)


def run_periodic(series, prep, oracle: bool = False) -> RunResult:
    """Periodic retrain every PERIOD samples on the last TAIL windows, with no gating.

    The unlabeled arm trains on every window in the tail. The oracle arm trains only on windows that
    do not overlap an anomaly, which is an upper bound a real system would not have.
    """
    fit_end, scaler, x, pca0 = prep
    pca = copy.deepcopy(pca0)
    T, F = x.shape
    tr = series.train_end
    ctx = contaminated_mask(_labels(series), W)
    thr = AdaptiveQuantileThreshold(2000, Q, 50)
    cal = pca.score(x)[fit_end:tr]
    thr.reset(cal[~np.isnan(cal)])
    ring = RingWindow(W, F)
    win = np.zeros((W, F), np.float32)
    tail = min(TAIL, tr - W)          # short series: use whatever history exists before train_end
    L = tail + W - 1
    deq = deque(x[tr - L:tr], maxlen=L)
    for v in x[tr - W + 1:tr]:
        ring.push(v)
    alarm = np.zeros(T, dtype=bool)
    updates, last = [], tr
    for t in range(tr, T):
        deq.append(x[t])
        ring.push(x[t])
        ring.fill(win)
        s = pca.score_window(win)
        alarm[t] = s > thr.threshold
        if not (oracle and ctx[t]):
            thr.add(s)
        if t - last >= PERIOD:
            A = np.asarray(deq, dtype=np.float32)
            wins = np.ascontiguousarray(window_view(A, W).transpose(0, 2, 1))
            tags = t - tail + 1 + np.arange(tail)
            if oracle:
                keep = ~ctx[tags]
                wins, tags = wins[keep], tags[keep]
            if len(wins) >= 200:
                pca.fit_windows(wins)
                updates.append((t, tags.copy()))
            last = t
    return RunResult("periodic_oracle" if oracle else "periodic", alarm, updates)


def run_adaptive(series, prep, name: str, overrides: dict) -> RunResult:
    fit_end, scaler, x, pca = prep
    F = series.values.shape[1]
    tr = series.train_end
    cfg = AdaptiveConfig(**overrides)
    det = AdaptiveDetector(cfg, scaler.mean_, scaler.std_, F)
    det.initialize(LinearAE.from_pca(pca, F), x[fit_end:tr])
    det.warm(series.values[tr - W + 1:tr])
    T = len(series.values)
    alarm = np.zeros(T, dtype=bool)
    updates = []
    for t in range(tr, T):
        out = det.step(series.values[t], t)
        alarm[t] = bool(out.alarm)
        if out.updated:
            updates.append((t, np.asarray(out.updated, dtype=np.int64)))
    return RunResult(name, alarm, updates, [e["t"] for e in det.events])


def run_metrics(series, res: RunResult):
    """Returns (metrics dict, rolling clean false-alarm rate, cumulative poisoning curve)."""
    T = len(res.alarm)
    idx = np.arange(T)
    tr = series.train_end
    ctx = contaminated_mask(_labels(series), W)
    test = idx >= tr
    clean = ~ctx & test
    alarm = res.alarm
    onset = min((d.onset for d in getattr(series, "drift_specs", ())), default=None)

    ev = event_metrics(_labels(series)[tr:], alarm[tr:].astype(int), PPD, window=W)

    delays, detected = [], 0
    # Events come from the labels, so real datasets (no synthetic metadata) work too
    events = [{"start": a, "end": b} for a, b in segments(_labels(series)) if a >= tr]
    for e in events:
        hit = np.flatnonzero(alarm[e["start"]:e["end"] + 1])
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))

    n_anom = int((ctx & test).sum())
    tags = np.concatenate([tg for _, tg in res.updates]) if res.updates else np.zeros(0, dtype=np.int64)
    tags = tags[tags >= tr]
    poisoning = float(ctx[np.unique(tags)].sum() / n_anom) if n_anom and tags.size else (0.0 if n_anom else np.nan)

    mark = np.zeros(T, dtype=bool)
    cum_at = np.zeros(T, dtype=np.float32)
    for tau, tg in sorted(res.updates, key=lambda u: u[0]):
        tg = tg[tg >= tr]
        mark[tg] = True
        cum_at[tau] = (mark & ctx).sum() / n_anom if n_anom else 0.0
    cum = np.maximum.accumulate(cum_at)

    a_c = np.cumsum((alarm & clean).astype(float))
    c_c = np.cumsum(clean.astype(float))
    fa_roll = np.full(T, np.nan, dtype=np.float32)
    for t in range(FA_SPAN, T):
        nc = c_c[t] - c_c[t - FA_SPAN]
        if nc >= FA_SPAN / 2:
            fa_roll[t] = (a_c[t] - a_c[t - FA_SPAN]) / nc

    baseline, recovery, storm = np.nan, np.nan, False
    if onset is not None:
        pre = clean & (idx >= tr) & (idx < onset)  # baseline is the clean alarm rate before onset
        baseline = float(alarm[pre].mean()) if pre.any() else np.nan
        if baseline == baseline:
            level = max(2 * baseline, 0.02)
            above = np.flatnonzero(np.nan_to_num(fa_roll[onset:], nan=0.0) > level)
            if above.size == 0:
                recovery = 0.0
            else:
                storm = True
                start = onset + int(above[0])
                below = np.flatnonzero(np.nan_to_num(fa_roll[start:], nan=1.0) <= level)
                recovery = float(below[0]) + (start - onset) if below.size else np.nan
    late = clean & (idx >= T - STEADY_SPAN)

    metrics = {
        "event_precision": ev["event_precision"],
        "event_recall": ev["event_recall"],
        "mean_delay_windows": float(np.mean(delays)) if delays else np.nan,
        "detected_event_frac": detected / len(events) if events else np.nan,
        "fa_per_day": ev["fa_per_day"],
        "steady_fa_rate": float(alarm[late].mean()) if late.any() else np.nan,
        "baseline_fa_rate": baseline,
        "recovery_windows": recovery,
        "storm": storm,
        "poisoning_rate": poisoning,
        "n_updates": len(res.updates),
        "n_confirms": len(res.confirms),
        "n_confirm_before_onset": sum(1 for c in res.confirms if onset is None or c < onset),
    }
    return metrics, fa_roll, cum


# ---- statistics ----

def boot_ci(values, B: int = 10000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(B, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on seed-paired values. NaN pairs are dropped.
    Returns (p, n_pairs, mean difference a - b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[keep], b[keep]
    if a.size < 6 or np.all(a == b):
        return np.nan, int(a.size), float(np.mean(a - b)) if a.size else np.nan
    p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    return p, int(a.size), float(np.mean(a - b))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out
