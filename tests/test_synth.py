import numpy as np
import pytest

from adad.synth import (AnomalySpec, DriftSpec, SCENARIOS, SynthConfig, generate, make_scenario)


def _cfg(**kw):
    base = dict(T=3000, F=3, train_end=500, seed=3, anomalies=(), drifts=())
    base.update(kw)
    return SynthConfig(**base)


def test_control_has_no_drift():
    s = make_scenario("control", seed=0)
    assert s.drift_labels.sum() == 0
    assert s.drift_phase.max() == 0


def test_train_region_is_clean_in_every_scenario():
    for name in SCENARIOS:
        s = make_scenario(name, seed=1)
        assert s.anomaly_labels[: s.train_end].sum() == 0, name
        assert s.drift_labels[: s.train_end].sum() == 0, name


def test_trend_drift_is_exact_level_shift():
    base = generate(_cfg())
    drifted = generate(_cfg(drifts=(DriftSpec("trend", onset=1000, duration=500, magnitude=2.0),)))
    t = np.arange(3000)
    expected = 2.0 * np.clip((t - 1000) / 500, 0, 1)  # amp = 1
    diff = drifted.values - base.values
    assert np.allclose(diff[:, 0], expected, atol=1e-9)
    assert np.allclose(diff[:, 2], expected, atol=1e-9)


def test_drift_phase_boundaries_for_step():
    s = generate(_cfg(drifts=(DriftSpec("step", onset=1000, duration=1, magnitude=1.0),)))
    assert s.drift_phase[999] == 0
    assert s.drift_phase[1000] == 1
    assert s.drift_phase[1001] == 2
    assert s.drift_labels[1000:].all() and not s.drift_labels[:1000].any()


def test_spike_magnitude_is_in_clean_sigma_units():
    base = generate(_cfg())
    a = generate(_cfg(anomalies=(AnomalySpec("spike", 1000, 2, 5.0, channels=(0,)),)))
    sigma = base.values[:500, 0].std()
    diff = a.values[1000:1002, 0] - base.values[1000:1002, 0]
    assert np.allclose(diff, 5.0 * sigma)
    assert a.anomaly_labels[1000:1002].all()
    assert a.anomaly_labels[1002] == 0
    assert a.anomaly_events[0]["kind"] == "spike"


def test_stuck_sensor_is_flat():
    a = generate(_cfg(anomalies=(AnomalySpec("stuck", 1000, 50, channels=(1,)),)))
    seg = a.values[1000:1050, 1]
    assert np.all(seg == a.values[999, 1])


def test_contextual_copies_segment_half_a_period_earlier():
    base = generate(_cfg())
    a = generate(_cfg(anomalies=(AnomalySpec("contextual", 1000, 20, channels=(0,)),)))
    shift = int(round(200 / 2))
    assert np.allclose(a.values[1000:1020, 0], base.values[1000 - shift:1020 - shift, 0])


def test_burst_increases_variance_only_inside_event():
    base = generate(_cfg())
    a = generate(_cfg(anomalies=(AnomalySpec("burst", 1000, 100, 3.0, channels=(0,)),)))
    assert np.allclose(a.values[:1000], base.values[:1000])
    assert np.allclose(a.values[1100:], base.values[1100:])
    assert a.values[1000:1100, 0].std() > 2 * base.values[1000:1100, 0].std()


def test_same_seed_is_deterministic():
    a = make_scenario("gradual_trend", seed=5)
    b = make_scenario("gradual_trend", seed=5)
    assert np.array_equal(a.values, b.values)
    assert np.array_equal(a.anomaly_labels, b.anomaly_labels)


def test_validation_rejects_drift_in_train_region():
    with pytest.raises(AssertionError):
        generate(_cfg(drifts=(DriftSpec("trend", onset=100, duration=10),)))


def test_validation_rejects_overlapping_events():
    with pytest.raises(AssertionError):
        generate(_cfg(anomalies=(AnomalySpec("spike", 1000, 50), AnomalySpec("spike", 1030, 5))))


def test_drift_scale_scales_magnitude():
    a = make_scenario("gradual_trend", seed=0, drift_scale=2.0)
    b = make_scenario("gradual_trend", seed=0, drift_scale=1.0)
    assert np.isclose(a.drift_specs[0].magnitude, 2 * b.drift_specs[0].magnitude)
