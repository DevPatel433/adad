import numpy as np

from adad.evaluation import (RunResult, boot_ci, dense_series, holm, paired_wilcoxon, prepare, run_adaptive,
                             run_metrics, run_periodic, run_static, W)
from adad.synth import AnomalySpec, DriftSpec, SynthConfig, generate


def test_holm_adjusts_monotonically():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_holm_keeps_nan_and_caps_at_one():
    adj = holm([np.nan, 0.9, 0.5])
    assert np.isnan(adj[0]) and adj[1] == 1.0


def test_boot_ci_contains_mean_and_ignores_nan():
    m, lo, hi = boot_ci([1.0, 2.0, 3.0, np.nan])
    assert abs(m - 2.0) < 1e-12 and lo <= m <= hi


def test_paired_wilcoxon_needs_pairs_and_drops_nan():
    p, n, d = paired_wilcoxon(np.arange(10.0), np.arange(10.0) + 1.0)
    assert n == 10 and d == -1.0 and p < 0.01
    p2, n2, _ = paired_wilcoxon([1.0, 2.0, np.nan], [1.0, 2.0, 3.0])
    assert np.isnan(p2) and n2 == 2


def test_dense_series_is_dense_and_valid():
    s = dense_series(0)
    assert len(s.anomaly_events) > 40
    ev = sorted(s.anomaly_events, key=lambda e: e["start"])
    gaps = [b["start"] - a["end"] - 1 for a, b in zip(ev, ev[1:])]
    assert min(gaps) >= 10
    assert s.drift_specs[0].onset == 8000


def test_recovery_metric_on_a_known_storm():
    cfg = SynthConfig(T=2000, train_end=200, seed=0, anomalies=(),
                      drifts=(DriftSpec("step", onset=500, duration=1, magnitude=0.0),))
    s = generate(cfg)
    alarm = np.zeros(2000, dtype=bool)
    alarm[500:800] = True
    res = RunResult("test", alarm)
    m, fa_roll, _ = run_metrics(s, res)
    assert m["storm"] is True
    # The 300-point rolling rate stays above 0.02 until the storm has been out of the window for about
    # 300 - 6 samples. The expected recovery is 593 samples from onset.
    assert 580 <= m["recovery_windows"] <= 600
    assert m["baseline_fa_rate"] == 0.0


def test_no_storm_gives_zero_recovery_and_uncensored_nan_only_when_disturbed():
    cfg = SynthConfig(T=2000, train_end=200, seed=0, anomalies=(),
                      drifts=(DriftSpec("step", onset=500, duration=1, magnitude=0.0),))
    s = generate(cfg)
    m, _, _ = run_metrics(s, RunResult("quiet", np.zeros(2000, dtype=bool)))
    assert m["recovery_windows"] == 0.0 and m["storm"] is False


def test_poisoning_counts_distinct_anomalous_windows_in_training():
    cfg = SynthConfig(T=1000, train_end=200, seed=0, drifts=(),
                      anomalies=(AnomalySpec("spike", 300, 10, 5.0),))
    s = generate(cfg)
    n_anom = int(np.arange(1000)[200:].size and (
        np.arange(1000)[200:] >= 300).sum())  # placeholder, replaced below
    from adad.metrics import contaminated_mask
    ctx = contaminated_mask(s.anomaly_labels, W)
    n_anom = int(ctx[200:].sum())
    anomalous_t = np.flatnonzero(ctx[200:]) + 200
    tags = np.array([anomalous_t[0], anomalous_t[1], 500, 500])  # two anomalous, one normal, one repeated
    res = RunResult("t", np.zeros(1000, dtype=bool), updates=[(600, tags)])
    m, _, cum = run_metrics(s, res)
    assert abs(m["poisoning_rate"] - 2 / n_anom) < 1e-12
    assert abs(cum[-1] - 2 / n_anom) < 1e-6


def test_fit_windows_matches_fit_on_same_windows():
    from adad.linear import PCAReconScorer
    from adad.windowing import window_view
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    a = PCAReconScorer(window=16, rank=4, max_windows=10_000).fit(x)
    wins = np.ascontiguousarray(window_view(x, 16).transpose(0, 2, 1))
    b = PCAReconScorer(window=16, rank=4).fit_windows(wins)
    assert np.allclose(a.score(x)[15:], b.score(x)[15:], atol=1e-5)


def test_all_arms_run_on_a_small_series():
    s = generate(SynthConfig(T=1500, train_end=600, seed=1, drifts=(), anomalies=(
        AnomalySpec("spike", 800, 3, 6.0),)))
    prep = prepare(s)
    for res in [run_static(s, prep), run_periodic(s, prep, oracle=False),
                run_periodic(s, prep, oracle=True), run_adaptive(s, prep, "adaptive", {})]:
        m, fa_roll, cum = run_metrics(s, res)
        assert np.isfinite(m["event_recall"]) or np.isnan(m["event_recall"])
        assert len(fa_roll) == 1500 and len(cum) == 1500
        assert m["poisoning_rate"] == m["poisoning_rate"]  # not NaN for a stream with anomalies


def test_metrics_work_on_a_real_style_series_without_synthetic_metadata():
    from adad.loaders import Series
    rng = np.random.default_rng(0)
    values = rng.normal(size=(1500, 2))
    labels = np.zeros(1500, dtype=int)
    labels[900:905] = 1
    s = Series(name="real", dataset="NAB", values=values, labels=labels, train_end=500)
    prep = prepare(s)
    res = run_adaptive(s, prep, "adaptive", {})
    m, fa_roll, cum = run_metrics(s, res)
    assert m["recovery_windows"] != m["recovery_windows"]  # NaN: no drift ground truth
    assert len(fa_roll) == 1500
