"""Phase 2: streaming pipeline. Handles one sample at a time with bounded memory.

Memory: every buffer is allocated once in __init__. The ring holds the last `window` samples,
and latency tracking uses a fixed-capacity ring. Nothing grows with stream length.
"""
from __future__ import annotations

import time
from time import perf_counter_ns

import numpy as np


class RingWindow:
    """Fixed-size ring of the most recent `window` samples."""

    def __init__(self, window: int, n_feat: int, dtype=np.float32):
        self.window = window
        self.buf = np.zeros((window, n_feat), dtype=dtype)
        self.pos = 0      # next slot to overwrite (also the oldest sample)
        self.count = 0

    @property
    def full(self) -> bool:
        return self.count >= self.window

    def push(self, x: np.ndarray) -> None:
        self.buf[self.pos] = x
        self.pos += 1
        if self.pos == self.window:
            self.pos = 0
        if self.count < self.window:
            self.count += 1

    def fill(self, out: np.ndarray) -> np.ndarray:
        """Copy the window into `out` (window, F) in chronological order. No allocation."""
        p, w = self.pos, self.window
        out[: w - p] = self.buf[p:]
        out[w - p:] = self.buf[:p]
        return out


class LatencyTracker:
    """Exact count, mean and max. Percentiles are over the most recent `capacity` samples.
    Memory is fixed at capacity * 8 bytes."""

    def __init__(self, budget_ms: float | None = None, capacity: int = 50_000):
        self.capacity = capacity
        self.ring = np.zeros(capacity, dtype=np.float64)  # nanoseconds
        self.budget_ms = budget_ms
        self.n = 0
        self.total_ns = 0
        self.max_ns = 0
        self.over_budget = 0

    def add(self, ns: int) -> None:
        self.ring[self.n % self.capacity] = ns
        self.n += 1
        self.total_ns += ns
        if ns > self.max_ns:
            self.max_ns = ns
        if self.budget_ms is not None and ns > self.budget_ms * 1e6:
            self.over_budget += 1

    def summary(self) -> dict:
        k = min(self.n, self.capacity)
        ms = self.ring[:k] / 1e6
        nan = float("nan")
        return {
            "n": self.n,
            "percentile_window": k,
            "p50_ms": float(np.percentile(ms, 50)) if k else nan,
            "p99_ms": float(np.percentile(ms, 99)) if k else nan,
            "mean_ms": self.total_ns / self.n / 1e6 if self.n else nan,
            "max_ms": self.max_ns / 1e6,
            "budget_ms": self.budget_ms,
            "frac_over_budget": self.over_budget / self.n if self.n else nan,
        }


class StreamSimulator:
    """Yields (index, timestamp, sample) one at a time. Samples are views, not copies.

    speed=None   as fast as possible (offline replay).
    speed=k      k samples per second, paced against a clock. If the consumer falls behind
                 schedule, samples are emitted without sleeping, so lag does not accumulate.
    """

    def __init__(self, values: np.ndarray, timestamps=None, start: int = 0, stop: int | None = None,
                 speed: float | None = None, clock=time.perf_counter, sleep=time.sleep):
        self.values = values
        self.timestamps = timestamps
        self.start = start
        self.stop = len(values) if stop is None else stop
        self.speed = speed
        self.clock = clock
        self.sleep = sleep

    def __iter__(self):
        t0 = self.clock()
        for i in range(self.start, self.stop):
            if self.speed:
                wait = (t0 + (i - self.start) / self.speed) - self.clock()
                if wait > 0:
                    self.sleep(wait)
            ts = self.timestamps[i] if self.timestamps is not None else i
            yield i, ts, self.values[i]


class StreamingDetector:
    """Scales each raw sample, pushes it into the ring, and scores the window once it is full.

    Scores match the batch scorer at the same endpoint. Warm-up samples return NaN.
    """

    def __init__(self, scorer, window: int, n_feat: int, mean, std, budget_ms: float = 10.0):
        self.scorer = scorer
        self.window = window
        self.mean = np.asarray(mean, dtype=np.float32)
        self.inv_std = (1.0 / np.asarray(std, dtype=np.float64)).astype(np.float32)
        self.ring = RingWindow(window, n_feat)
        self.win = np.zeros((window, n_feat), dtype=np.float32)
        self.scaled = np.zeros(n_feat, dtype=np.float32)
        self.model_latency = LatencyTracker(budget_ms)
        self.step_latency = LatencyTracker(budget_ms)

    def step(self, x: np.ndarray) -> float:
        t0 = perf_counter_ns()
        np.subtract(x, self.mean, out=self.scaled)
        np.multiply(self.scaled, self.inv_std, out=self.scaled)
        self.ring.push(self.scaled)
        if not self.ring.full:
            return float("nan")
        self.ring.fill(self.win)
        m0 = perf_counter_ns()
        s = self.scorer.score_window(self.win)
        m1 = perf_counter_ns()
        self.model_latency.add(m1 - m0)
        self.step_latency.add(m1 - t0)
        return s
