import numpy as np
import pytest

from adad.adaptive import (AdaptiveConfig, AdaptiveDetector, AdaptiveQuantileThreshold, DriftMonitor,
                           Item, Quarantine, Reservoir, TokenBucket, ks_critical, ks_stat, robust_regime_scores)
from adad.linear import PCAReconScorer
from adad.linear_ae import LinearAE
from adad.preprocess import StandardScaler
from adad.synth import SynthConfig, generate


def _control(seed, T, train_end, anomalies=()):
    return generate(SynthConfig(T=T, train_end=train_end, seed=seed, anomalies=anomalies, drifts=()))
from adad.windowing import window_view


# ---- KS test ----

def test_ks_identical_samples_give_zero():
    rng = np.random.default_rng(0)
    a = np.sort(rng.normal(size=200))
    assert ks_stat(a, a.copy()) == 0.0


def test_ks_disjoint_samples_give_one():
    assert ks_stat(np.arange(10.0), np.arange(20.0, 30.0)) == 1.0


def test_ks_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(0.4, 1, size=150)
    assert abs(ks_stat(np.sort(a), b) - scipy_stats.ks_2samp(a, b).statistic) < 1e-12


def test_ks_critical_shrinks_with_sample_size():
    assert ks_critical(1000, 1000, 1e-3) < ks_critical(100, 100, 1e-3)


# ---- adaptive threshold ----

def test_threshold_tracks_recent_quantile_and_stays_bounded():
    rng = np.random.default_rng(0)
    thr = AdaptiveQuantileThreshold(capacity=200, q=0.9, refresh_every=10)
    vals = rng.uniform(size=1000)
    for v in vals:
        thr.add(v)
    assert thr.buf.shape == (200,)
    assert abs(thr.threshold - np.quantile(vals[-200:], 0.9)) < 1e-12


def test_threshold_reset_uses_new_values():
    thr = AdaptiveQuantileThreshold(capacity=500, q=0.9, refresh_every=10)
    thr.reset(np.arange(100.0))
    assert abs(thr.threshold - np.quantile(np.arange(100.0), 0.9)) < 1e-12


# ---- quarantine ----

def test_quarantine_release_since_releases_and_clears():
    q = Quarantine(10)
    for t in range(1, 6):
        q.add(Item(t, np.zeros(1), 0.0))
    out = q.release_since(3)
    assert [it.t for it in out] == [3, 4, 5]
    assert len(q) == 0
    assert q.dropped == 2  # t=1 and t=2 were older than the streak and were discarded


def test_quarantine_is_bounded():
    q = Quarantine(3)
    for t in range(10):
        q.add(Item(t, np.zeros(1), 0.0))
    assert len(q) == 3 and q.dropped == 7


def test_quarantine_expires_old_entries():
    q = Quarantine(20)
    for t in range(1, 11):
        q.add(Item(t, np.zeros(1), 0.0))
    q.expire_before(6)
    assert [it.t for it in q.items] == [6, 7, 8, 9, 10]


def test_quarantine_discard_all_counts():
    q = Quarantine(5)
    q.add(Item(1, np.zeros(1), 0.0))
    assert q.discard_all() == 1 and len(q) == 0


# ---- rate limit and replay ----

def test_token_bucket_limits_consumption_and_refills():
    b = TokenBucket(2.0, 0.5)
    assert b.try_consume() and b.try_consume()
    assert not b.try_consume()
    b.tick()
    b.tick()  # refill 1.0
    assert b.try_consume()
    assert not b.try_consume()


def test_reservoir_is_bounded_and_draws_only_from_stream():
    r = Reservoir(10, (2,), np.random.default_rng(0))
    for t in range(1000):
        r.offer(np.full(2, t, dtype=np.float32), t)
    assert r.n == 10 and r.tags.shape == (10,)
    assert r.tags.min() >= 0 and r.tags.max() < 1000
    _, tags = r.sample(5)
    assert set(tags.tolist()) <= set(r.tags.tolist())


def test_reservoir_is_roughly_uniform_over_stream():
    r = Reservoir(1000, (1,), np.random.default_rng(0))
    for t in range(10000):
        r.offer(np.zeros(1, dtype=np.float32), t)
    assert abs(r.tags.mean() - 4999.5) < 500


# ---- linear autoencoder ----

def _lae(seed=0, window=4, F=2, k=3):
    rng = np.random.default_rng(seed)
    D = window * F
    W, _ = np.linalg.qr(rng.normal(size=(D, k)))
    mu = rng.normal(size=D) * 0.1
    return LinearAE(mu, W, window, F), rng


def test_linear_ae_gradient_matches_finite_difference():
    model, rng = _lae()
    windows = rng.normal(size=(5, model.window, model.F))
    _, gW, gmu = model.loss_and_grads(windows)
    eps = 1e-6
    for i, j in [(0, 0), (3, 1), (7, 2)]:
        Wp, Wm = model.W.copy(), model.W.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        lp = LinearAE(model.mu, Wp, model.window, model.F).loss_and_grads(windows)[0]
        lm = LinearAE(model.mu, Wm, model.window, model.F).loss_and_grads(windows)[0]
        assert abs((lp - lm) / (2 * eps) - gW[i, j]) < 1e-6
    for i in [0, 4]:
        mp, mm = model.mu.copy(), model.mu.copy()
        mp[i] += eps
        mm[i] -= eps
        lp = LinearAE(mp, model.W, model.window, model.F).loss_and_grads(windows)[0]
        lm = LinearAE(mm, model.W, model.window, model.F).loss_and_grads(windows)[0]
        assert abs((lp - lm) / (2 * eps) - gmu[i]) < 1e-6


def test_linear_ae_sgd_reduces_loss_and_keeps_orthonormal_columns():
    model, rng = _lae(seed=2)
    windows = rng.normal(size=(64, model.window, model.F))
    before = model.loss_and_grads(windows)[0]
    model.sgd_step(windows, lr=0.05, clip=10.0)
    after = model.loss_and_grads(windows)[0]
    assert after < before
    assert np.allclose(model.W.T @ model.W, np.eye(model.k), atol=1e-10)


def test_linear_ae_stream_scores_match_batch():
    model, rng = _lae(seed=3)
    windows = rng.normal(size=(20, model.window, model.F))
    batch, _ = model.score_batch(windows)
    single = np.array([model.score_window(w)[0] for w in windows])
    assert np.allclose(batch, single)


def test_linear_ae_from_pca_matches_pca_scores():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(600, 3)).cumsum(0) * 0 + rng.normal(size=(600, 3))
    pca = PCAReconScorer(window=8, rank=4).fit(x[:300])
    model = LinearAE.from_pca(pca, n_feat=3)
    ours = model.score_batch(np.ascontiguousarray(window_view(x, 8).transpose(0, 2, 1), dtype=np.float32))[0]
    theirs = pca.score(x.astype(np.float32))[7:]
    assert np.allclose(ours, theirs[: len(ours)], atol=1e-4)


# ---- drift monitor: persistence gate ----

def _monitor():
    cfg = AdaptiveConfig(ref_size=500, recent_size=100, ks_thin=1, check_every=20, persistence=8, alpha=1e-3)
    dm = DriftMonitor(cfg)
    dm.set_reference(np.random.default_rng(0).normal(size=500))
    return dm


def test_drift_monitor_ignores_short_burst():
    rng = np.random.default_rng(1)
    dm = _monitor()
    t, events = 0, []
    for _ in range(600):
        events.append(dm.observe(t, rng.normal(), 0.0))
        t += 1
    for _ in range(60):  # short burst, breadth on every channel
        events.append(dm.observe(t, rng.normal(3.0, 1.0), 1.0))
        t += 1
    for _ in range(300):
        events.append(dm.observe(t, rng.normal(), 0.0))
        t += 1
    assert "confirm" not in events


def test_drift_monitor_confirms_sustained_shift():
    rng = np.random.default_rng(2)
    dm = _monitor()
    t, events = 0, []
    for _ in range(300):
        events.append(dm.observe(t, rng.normal(), 0.0))
        t += 1
    for _ in range(400):
        events.append(dm.observe(t, rng.normal(3.0, 1.0), 1.0))
        t += 1
    assert "confirm" in events
    assert events.index("confirm") < 300 + 400


def test_drift_monitor_requires_breadth():
    rng = np.random.default_rng(3)
    dm = _monitor()
    t, events = 0, []
    for _ in range(300):
        events.append(dm.observe(t, rng.normal(), 0.0))
        t += 1
    for _ in range(400):  # shift present, but only one channel elevated
        events.append(dm.observe(t, rng.normal(3.0, 1.0), 0.1))
        t += 1
    assert "confirm" not in events


# ---- detector behaviour ----

def _detector(series, **overrides):
    fit_end = int(series.train_end * 0.5)
    scaler = StandardScaler().fit(series.values[:fit_end])
    x = scaler.transform(series.values).astype(np.float32)
    cfg = AdaptiveConfig(**overrides)
    pca = PCAReconScorer(cfg.window, rank=8, seed=0).fit(x[:fit_end])
    model = LinearAE.from_pca(pca, series.values.shape[1])
    det = AdaptiveDetector(cfg, scaler.mean_, scaler.std_, series.values.shape[1])
    det.initialize(model, x[fit_end:series.train_end])
    det.warm(series.values[series.train_end - cfg.window + 1:series.train_end])
    return det


def test_updates_only_use_accepted_windows():
    s = _control(0, 8000, 3000)
    det = _detector(s)
    accepted_t = set()
    used = []
    for t in range(s.train_end, len(s.values)):
        out = det.step(s.values[t], t)
        if out.accepted:
            accepted_t.add(t)
        used.extend(out.updated)
    real_used = [t for t in used if t >= s.train_end]
    assert set(real_used) <= accepted_t


def test_rate_limit_caps_number_of_updates():
    s = _control(1, 6000, 2000)
    det = _detector(s, bucket_capacity=2.0, bucket_refill=0.0, n_steps=2)
    for t in range(s.train_end, len(s.values)):
        det.step(s.values[t], t)
    assert det.n_updates == 1  # 2 tokens buy one update of 2 steps, and nothing refills


def test_per_update_step_size_is_bounded():
    s = _control(2, 6000, 2000)
    cfg_kw = dict(lr=0.5, clip=0.5)
    det = _detector(s, **cfg_kw)
    for t in range(s.train_end, len(s.values)):
        det.step(s.values[t], t)
    assert det.n_updates > 0
    assert det.max_step_size <= 0.5 * 0.5 + 1e-12


def test_detector_memory_is_bounded():
    s = _control(3, 8000, 3000)
    det = _detector(s)
    shapes = (det.reservoir.buf.shape, det.ring.buf.shape, det.thr.buf.shape)
    for t in range(s.train_end, len(s.values)):
        det.step(s.values[t], t)
    assert (det.reservoir.buf.shape, det.ring.buf.shape, det.thr.buf.shape) == shapes
    assert len(det.quarantine) <= det.cfg.quarantine_cap
    assert len(det.accepted) <= det.accepted.maxlen


def test_no_confirmed_drift_on_stationary_control():
    s = _control(0, 12000, 4000)
    det = _detector(s)
    for t in range(s.train_end, len(s.values)):
        det.step(s.values[t], t)
    assert det.events == []


def test_robust_regime_scores_drops_spikes_keeps_regime():
    rng = np.random.default_rng(0)
    regime = rng.normal(1.0, 0.05, size=300)
    spiked = np.concatenate([regime, [6.0, 7.0, 5.5]])
    kept = robust_regime_scores(spiked, 5.0)
    assert kept.max() < 2.0 and kept.size == 300
    ramp = np.linspace(0.0, 1.5, 500)  # a sustained ramp is a regime, not a spike
    assert robust_regime_scores(ramp, 5.0).size == 500
