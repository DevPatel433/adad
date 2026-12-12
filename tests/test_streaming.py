import numpy as np

from adad.linear import PCAReconScorer
from adad.streaming import LatencyTracker, RingWindow, StreamingDetector, StreamSimulator


def test_ring_fill_is_chronological_after_wraparound():
    r = RingWindow(3, 1)
    for v in [1, 2, 3, 4, 5]:
        r.push(np.array([v], dtype=np.float32))
    out = np.zeros((3, 1), dtype=np.float32)
    r.fill(out)
    assert out[:, 0].tolist() == [3, 4, 5]


def test_ring_not_full_until_window_filled():
    r = RingWindow(4, 2)
    for _ in range(3):
        r.push(np.ones(2, dtype=np.float32))
    assert not r.full
    r.push(np.ones(2, dtype=np.float32))
    assert r.full


def test_streaming_scores_match_batch_scores():
    rng = np.random.default_rng(0)
    t = np.arange(800)
    x = np.stack([np.sin(2 * np.pi * t / 40 + f) for f in range(3)], axis=1) + 0.05 * rng.standard_normal((800, 3))
    mean, std = x[:400].mean(0), x[:400].std(0)
    xs = ((x - mean) / std).astype(np.float32)

    w = 16
    scorer = PCAReconScorer(window=w, rank=4).fit(xs[:400])
    det = StreamingDetector(scorer, w, 3, mean, std, budget_ms=10.0)
    stream = np.array([det.step(x[i]) for i in range(len(x))])
    batch = scorer.score(xs)

    assert np.isnan(stream[: w - 1]).all()
    assert np.allclose(stream[w - 1:], batch[w - 1:], atol=1e-4)


def test_memory_buffers_do_not_grow():
    scorer_stub = type("S", (), {"score_window": lambda self, win: float(win.sum() * 0.0)})()
    det = StreamingDetector(scorer_stub, 8, 2, np.zeros(2), np.ones(2), budget_ms=10.0)
    shapes_before = (det.ring.buf.shape, det.win.shape, det.model_latency.ring.shape)
    for i in range(5000):
        det.step(np.array([float(i), 1.0]))
    shapes_after = (det.ring.buf.shape, det.win.shape, det.model_latency.ring.shape)
    assert shapes_before == shapes_after
    assert det.model_latency.n == 5000 - 7


def test_latency_tracker_is_bounded_and_reports_percentiles():
    lt = LatencyTracker(budget_ms=1.0, capacity=100)
    for i in range(1000):
        lt.add(i * 1000)  # 0 .. 0.999 ms
    assert lt.ring.shape == (100,)
    s = lt.summary()
    assert s["n"] == 1000
    assert s["percentile_window"] == 100
    assert abs(s["max_ms"] - 0.999) < 1e-9
    assert s["frac_over_budget"] == 0.0
    assert 0.9 <= s["p50_ms"] <= 1.0  # percentiles cover the most recent 100 samples


def test_latency_tracker_counts_budget_violations():
    lt = LatencyTracker(budget_ms=1.0)
    lt.add(2_000_000)  # 2 ms
    lt.add(500_000)    # 0.5 ms
    assert lt.summary()["frac_over_budget"] == 0.5


def test_simulator_paces_to_schedule_without_catch_up_sleeps():
    clock_state = {"t": 0.0}
    sleeps = []

    def clock():
        return clock_state["t"]

    def sleep(d):
        sleeps.append(d)
        clock_state["t"] += d

    values = np.zeros((10, 1))
    sim = StreamSimulator(values, speed=10.0, clock=clock, sleep=sleep)
    for _ in sim:
        pass
    assert abs(clock_state["t"] - 0.9) < 1e-9  # 10 samples at 10/s: last one due at 0.9 s

    # Consumer that is slower than the replay rate: samples are emitted without sleeping
    clock_state["t"] = 0.0
    sleeps.clear()
    sim = StreamSimulator(values, speed=10.0, clock=clock, sleep=sleep)
    for _ in sim:
        clock_state["t"] += 0.25  # processing takes longer than the 0.1 s interval
    assert sleeps == []


def test_simulator_yields_views_in_order():
    values = np.arange(12, dtype=float).reshape(6, 2)
    out = [(i, x.copy()) for i, _, x in StreamSimulator(values, start=2, stop=5)]
    assert [i for i, _ in out] == [2, 3, 4]
    assert np.array_equal(out[0][1], values[2])
