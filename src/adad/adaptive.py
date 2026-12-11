"""Phase 4: adaptive detector. Adapts to drift and resists absorbing anomalies.

Per window:
  score      reconstruction error from LinearAE
  threshold  AdaptiveQuantileThreshold over accepted scores. No fixed value.
  quarantine windows above the threshold are held out of every update and threshold estimate
  drift      DriftMonitor runs a KS test of recent scores against a reference, with a persistence gate
             and a breadth check across channels
  confirm    on confirmed drift, release the quarantined windows from the streak, rebase the
             reference and the threshold onto the new regime
  update     bounded SGD on a replay reservoir plus recent accepted windows, rate limited by a token bucket

Ablation switches in AdaptiveConfig turn each safeguard off. Turning all of them off gives a naive
online learner that updates on every window.
"""
from __future__ import annotations

from collections import deque, namedtuple
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .linear_ae import LinearAE
from .streaming import LatencyTracker, RingWindow
from .windowing import window_view

Item = namedtuple("Item", "t win score")
StepOut = namedtuple("StepOut", "t score threshold alarm accepted drift_event updated")


@dataclass
class AdaptiveConfig:
    window: int = 64
    q: float = 0.99
    guard_mult: float = 2.0     # scores above guard_mult * calibration threshold never enter the threshold estimate
    thr_capacity: int = 2000
    thr_refresh: int = 50
    reset_mad_k: float = 5.0    # robust-sigma cut for threshold resets after a confirmed drift
    confirm_floor: float | None = None  # if set, confirmation also needs this quantile of recent scores above the reference q90
    guard_kind: str = "fixed"         # "fixed": guard_mult x calibration threshold; "regime": reference median + guard_k robust sigmas
    guard_k: float = 5.0
    strict_reservoir: bool = False     # replay only windows scored below the calibration threshold
    cap_reset_at_guard: bool = False   # clip threshold-reset values to the guard
    release_mad_k: float | None = None  # if set, release only quarantined windows within this robust-sigma band of the streak
    ref_size: int = 1000        # raw samples; should span several periods of the score process
    recent_size: int = 200      # raw samples; should span at least one full period
    ks_thin: int = 2            # KS uses every ks_thin-th score, since overlapping windows are autocorrelated
    alpha: float = 1e-3
    check_every: int = 50
    persistence: int = 4
    breadth_min: float = 0.5
    hist_cap: int = 4096
    quarantine_cap: int = 1024
    quarantine_horizon: int = 1000
    reservoir_cap: int = 512
    update_every: int = 32
    batch_size: int = 32
    replay_frac: float = 0.5
    n_steps: int = 2
    lr: float = 0.1
    clip: float = 0.5
    bucket_capacity: float = 4.0
    bucket_refill: float = 0.02
    budget_ms: float = 10.0
    seed: int = 0
    # ablation switches
    use_quarantine: bool = True
    use_drift_confirm: bool = True
    use_replay: bool = True
    use_rate_limit: bool = True
    adapt_threshold: bool = True
    adapt_model: bool = True


class AdaptiveQuantileThreshold:
    """Quantile of the most recent `capacity` accepted scores. Refreshed every `refresh_every` adds."""

    def __init__(self, capacity: int, q: float, refresh_every: int):
        self.cap = capacity
        self.q = q
        self.refresh_every = refresh_every
        self.buf = np.zeros(capacity)
        self.n = 0
        self._since = 0
        self._thr = np.inf

    def __len__(self):
        return min(self.n, self.cap)

    @property
    def threshold(self) -> float:
        return self._thr

    def refresh(self):
        if len(self):
            self._thr = float(np.quantile(self.buf[:len(self)], self.q))
        self._since = 0

    def add(self, score: float):
        self.buf[self.n % self.cap] = score
        self.n += 1
        self._since += 1
        if self._since >= self.refresh_every:
            self.refresh()

    def reset(self, values):
        v = np.asarray(values, dtype=float)[-self.cap:]
        self.buf[:len(v)] = v
        self.n = len(v)
        self.refresh()


def robust_regime_scores(scores: np.ndarray, k: float) -> np.ndarray:
    """Drop isolated spikes before a threshold reset. Keeps scores within k robust sigmas of the median.
    A sustained regime change survives the filter. Short anomaly bursts and spikes do not."""
    if scores.size == 0:
        return scores
    med = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - med))
    if mad <= 0:
        return scores
    return scores[scores <= med + k * mad]


def ks_stat(a_sorted: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic. a_sorted must be sorted."""
    b = np.sort(b)
    n, m = len(a_sorted), len(b)
    grid = np.concatenate([a_sorted, b])
    cdf_a = np.searchsorted(a_sorted, grid, side="right") / n
    cdf_b = np.searchsorted(b, grid, side="right") / m
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_critical(n: int, m: int, alpha: float) -> float:
    c = np.sqrt(-0.5 * np.log(alpha / 2.0))
    return float(c * np.sqrt((n + m) / (n * m)))


class Reservoir:
    """Algorithm R. Uniform sample over every window offered so far, with bounded memory."""

    def __init__(self, capacity: int, shape, rng: np.random.Generator):
        self.cap = capacity
        self.buf = np.zeros((capacity,) + tuple(shape), dtype=np.float32)
        self.tags = np.full(capacity, -1, dtype=np.int64)
        self.n = 0
        self.seen = 0
        self.rng = rng

    def offer(self, item: np.ndarray, tag: int):
        self.seen += 1
        if self.n < self.cap:
            self.buf[self.n] = item
            self.tags[self.n] = tag
            self.n += 1
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.cap:
                self.buf[j] = item
                self.tags[j] = tag

    def sample(self, k: int):
        if self.n == 0 or k <= 0:
            return self.buf[:0], self.tags[:0]
        idx = self.rng.integers(0, self.n, size=k)
        return self.buf[idx], self.tags[idx]


class TokenBucket:
    """Rate limit on update steps. Each SGD step consumes one token; tokens refill per sample."""

    def __init__(self, capacity: float, refill: float):
        self.capacity = capacity
        self.refill = refill
        self.tokens = capacity

    def tick(self):
        self.tokens = min(self.capacity, self.tokens + self.refill)

    def try_consume(self, n: float = 1.0) -> bool:
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False


class Quarantine:
    """Bounded FIFO of held windows. Oldest entries are dropped when full or expired."""

    def __init__(self, capacity: int):
        self.cap = capacity
        self.items: deque = deque()
        self.dropped = 0

    def __len__(self):
        return len(self.items)

    def add(self, item: Item):
        if len(self.items) >= self.cap:
            self.items.popleft()
            self.dropped += 1
        self.items.append(item)

    def expire_before(self, t_min: int):
        while self.items and self.items[0].t < t_min:
            self.items.popleft()
            self.dropped += 1

    def release_since(self, t0: int) -> list:
        out = [it for it in self.items if it.t >= t0]
        self.dropped += len(self.items) - len(out)
        self.items.clear()
        return out

    def discard_all(self) -> int:
        n = len(self.items)
        self.dropped += n
        self.items.clear()
        return n


class DriftMonitor:
    """KS test of recent scores against a reference, with a persistence gate.

    observe() returns "confirm" once the KS test has fired for `persistence` consecutive checks
    and median breadth is above breadth_min. It returns "reset" when a streak breaks, and "none"
    otherwise. A burst shorter than the persistence horizon never confirms.
    """

    def __init__(self, cfg: AdaptiveConfig):
        self.cfg = cfg
        self.ref = np.zeros(0)
        self.recent_s: deque = deque(maxlen=cfg.recent_size)
        self.recent_b: deque = deque(maxlen=cfg.recent_size)
        self.hist: deque = deque(maxlen=cfg.hist_cap)
        self.streak = 0
        self.streak_start = None
        self.since_check = 0
        self.last_D = 0.0
        self.last_crit = np.inf

    def set_reference(self, scores):
        s = np.asarray(scores, dtype=float)[-self.cfg.ref_size:]
        self.ref = np.sort(s[::self.cfg.ks_thin])
        self.ref_med = float(np.median(self.ref)) if self.ref.size else np.nan
        self.ref_mad = float(1.4826 * np.median(np.abs(self.ref - self.ref_med))) if self.ref.size else np.nan

    def scores_since(self, t0: int) -> np.ndarray:
        return np.array([s for (t, s) in self.hist if t >= t0], dtype=float)

    def observe(self, t: int, score: float, breadth: float) -> str:
        cfg = self.cfg
        self.recent_s.append(score)
        self.recent_b.append(breadth)
        self.hist.append((t, score))
        self.since_check += 1
        if self.ref.size == 0 or len(self.recent_s) < cfg.recent_size or self.since_check < cfg.check_every:
            return "none"
        self.since_check = 0
        recent = np.asarray(self.recent_s, dtype=float)[::cfg.ks_thin]
        D = ks_stat(self.ref, recent)
        crit = ks_critical(self.ref.size, recent.size, cfg.alpha)
        self.last_D, self.last_crit = D, crit
        elevated = D > crit and np.median(recent) > np.median(self.ref)
        if elevated and cfg.confirm_floor is not None:
            elevated = np.quantile(recent, cfg.confirm_floor) > np.quantile(self.ref, 0.9)
        if elevated:
            if self.streak == 0:
                self.streak_start = t
            self.streak += 1
            if self.streak >= cfg.persistence and np.median(np.asarray(self.recent_b)) >= cfg.breadth_min:
                return "confirm"
            return "none"
        if self.streak > 0:
            self.streak = 0
            self.streak_start = None
            return "reset"
        return "none"

    def confirm(self, t: int) -> int:
        """Rebase the reference onto scores since the streak began. Returns the streak start."""
        t0 = self.streak_start if self.streak_start is not None else t
        new = self.scores_since(t0)
        if new.size >= self.cfg.recent_size:
            self.set_reference(new)
        else:
            self.set_reference(np.asarray(self.recent_s, dtype=float))
        self.streak = 0
        self.streak_start = None
        self.recent_s.clear()
        self.recent_b.clear()
        self.since_check = 0
        return t0


class AdaptiveDetector:
    def __init__(self, cfg: AdaptiveConfig, mean, std, n_feat: int):
        self.cfg = cfg
        self.W = cfg.window
        self.F = n_feat
        self.mean = np.asarray(mean, dtype=np.float32)
        self.inv_std = (1.0 / np.asarray(std, dtype=np.float64)).astype(np.float32)
        self.ring = RingWindow(self.W, self.F)
        self.win = np.zeros((self.W, self.F), dtype=np.float32)
        self.scaled = np.zeros(self.F, dtype=np.float32)
        self.rng = np.random.default_rng(cfg.seed)
        self.model: LinearAE | None = None
        self.ch_thr = None
        self.guard = np.inf
        self.thr = AdaptiveQuantileThreshold(cfg.thr_capacity, cfg.q, cfg.thr_refresh)
        self.drift = DriftMonitor(cfg)
        self.quarantine = Quarantine(cfg.quarantine_cap)
        self.reservoir = Reservoir(cfg.reservoir_cap, (self.W, self.F), self.rng)
        self.accepted: deque = deque(maxlen=max(4 * cfg.update_every, cfg.batch_size))
        self.bucket = TokenBucket(cfg.bucket_capacity, cfg.bucket_refill)
        self.latency = LatencyTracker(budget_ms=cfg.budget_ms)
        self.events: list = []
        self.n_updates = 0
        self.n_resets = 0
        self.max_step_size = 0.0

    def initialize(self, model: LinearAE, x_cal_scaled: np.ndarray):
        """Calibrate on a normal region (already scaled). No updates happen here."""
        self.model = model
        wins = np.ascontiguousarray(window_view(x_cal_scaled, self.W).transpose(0, 2, 1), dtype=np.float32)
        s, ch = model.score_batch(wins)
        self.thr.reset(s)
        self.cal_thr = self.thr.threshold
        self.guard = self.cfg.guard_mult * self.thr.threshold
        self.ch_thr = np.quantile(ch, self.cfg.q, axis=0)
        self.drift.set_reference(s)
        for i in self.rng.choice(len(wins), size=min(self.cfg.reservoir_cap, len(wins)), replace=False):
            self.reservoir.offer(wins[i], tag=-1)  # calibration windows count as known normal

    def _guard(self) -> float:
        if self.cfg.guard_kind == "fixed":
            return self.guard
        m, sc = self.drift.ref_med, self.drift.ref_mad
        if not np.isfinite(m) or not np.isfinite(sc) or sc <= 0:
            return self.guard
        return m + self.cfg.guard_k * sc

    def _scale_push(self, x_raw):
        np.subtract(x_raw, self.mean, out=self.scaled)
        np.multiply(self.scaled, self.inv_std, out=self.scaled)
        self.ring.push(self.scaled)

    def warm(self, values_raw):
        """Fill the ring with samples that precede the first scored step. Nothing is scored."""
        for x in values_raw:
            self._scale_push(x)

    def step(self, x_raw, t: int) -> StepOut:
        cfg = self.cfg
        t0 = perf_counter_ns()
        self._scale_push(x_raw)
        if not self.ring.full:
            return StepOut(t, np.nan, np.nan, False, False, "none", [])
        self.ring.fill(self.win)
        s, ch = self.model.score_window(self.win)
        breadth = float(np.mean(ch > self.ch_thr))
        thr = self.thr.threshold
        alarm = bool(s > thr)
        self.bucket.tick()

        accepted = False
        if cfg.use_quarantine and alarm:
            self.quarantine.add(Item(t, self.win.copy(), s))
            # Scores between the threshold and the guard still inform the quantile. Leaving them out
            # would censor the estimate: it would only ever see scores below the threshold it sets.
            if cfg.adapt_threshold and s <= self._guard():
                self.thr.add(s)
        else:
            accepted = True
            if cfg.adapt_threshold:
                self.thr.add(s)
            w = self.win.copy()
            self.accepted.append(Item(t, w, s))
            if not cfg.strict_reservoir or s <= self.cal_thr:
                self.reservoir.offer(w, t)

        event = "none"
        if cfg.use_drift_confirm:
            event = self.drift.observe(t, s, breadth)
            if event == "confirm":
                self._confirm(t)
            elif event == "reset":
                self.n_resets += 1
                if cfg.use_quarantine:
                    self.quarantine.discard_all()
        if cfg.use_quarantine and self.drift.streak == 0:
            self.quarantine.expire_before(t - cfg.quarantine_horizon)

        updated = []
        if cfg.adapt_model and len(self.accepted) >= cfg.update_every:
            k = self._take_steps()
            if k > 0:
                X, tags = self._batch()
                if X.shape[0] > 0:
                    for _ in range(k):
                        _, norm = self.model.sgd_step(X, cfg.lr, cfg.clip)
                        self.max_step_size = max(self.max_step_size, cfg.lr * min(norm, cfg.clip))
                    updated = tags
                    self.n_updates += 1
                self.accepted.clear()
        self.latency.add(perf_counter_ns() - t0)
        return StepOut(t, s, thr, alarm, accepted, event, updated)

    def _confirm(self, t: int):
        t0 = self.drift.confirm(t)
        released = self.quarantine.release_since(t0) if self.cfg.use_quarantine else []
        if released and self.cfg.release_mad_k is not None:
            streak = self.drift.scores_since(t0)
            med = np.median(streak)
            mad = 1.4826 * np.median(np.abs(streak - med))
            if mad > 0:
                released = [it for it in released if it.score <= med + self.cfg.release_mad_k * mad]
        for it in released:
            self.accepted.append(it)
            self.reservoir.offer(it.win, it.t)
        if self.cfg.adapt_threshold:
            new_scores = robust_regime_scores(self.drift.scores_since(t0), self.cfg.reset_mad_k)
            if self.cfg.cap_reset_at_guard:
                g = self._guard()
                new_scores = new_scores[new_scores <= g] if (new_scores <= g).any() else new_scores
            if new_scores.size:
                self.thr.reset(new_scores)
        self.events.append({"t": t, "streak_start": t0, "n_released": len(released)})

    def _take_steps(self) -> int:
        if not self.cfg.use_rate_limit:
            return self.cfg.n_steps
        k = 0
        while k < self.cfg.n_steps and self.bucket.try_consume(1.0):
            k += 1
        return k

    def _batch(self):
        cfg = self.cfg
        n_rep = int(round(cfg.batch_size * cfg.replay_frac)) if (cfg.use_replay and self.reservoir.n > 0) else 0
        new = list(self.accepted)
        n_new = min(cfg.batch_size - n_rep, len(new))
        X_parts, tags = [], []
        if n_new > 0:
            pick = self.rng.choice(len(new), size=n_new, replace=False)
            X_parts.append(np.stack([new[i].win for i in pick]))
            tags.extend(new[i].t for i in pick)
        if n_rep > 0:
            Xr, tr = self.reservoir.sample(n_rep)
            X_parts.append(Xr)
            tags.extend(int(v) for v in tr)
        if not X_parts:
            return np.zeros((0, self.W, self.F), dtype=np.float32), []
        return np.concatenate(X_parts), tags
