"""Phase 3: controlled drift and anomaly generator.

Drift and anomalies are kept as two separate label streams:
  drift_labels / drift_phase   regime change in the normal process (0 none, 1 transition, 2 settled)
  anomaly_labels / events      injected abnormal behavior the detector should alarm on

Base process per channel:  level(t) + amp * sin(phase(t)) + AR(1) noise + slow wander

The slow wander is a mean-reverting AR(1) with phi = 0.999 and stationary std rw_sigma. It moves
slowly like a random walk, but its variance stays bounded, so the control scenario is stationary.
A plain random walk made the control drift in variance and produced false alarms with no drift.
  - trend and step drifts change level(t)
  - seasonal drift changes period(t), so the frequency changes while the marginal stays similar

Drifts never touch the clean train region [0, train_end). Anomalies are injected after the
base process, and their magnitudes are expressed in units of the clean per-channel sigma.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DRIFT_KINDS = ("trend", "seasonal", "step")
ANOMALY_KINDS = ("spike", "contextual", "burst", "stuck")
MIN_EVENT_GAP = 10


@dataclass(frozen=True)
class DriftSpec:
    kind: str                       # trend | seasonal | step
    onset: int
    duration: int = 1               # transition length; step ignores it and uses 1
    magnitude: float = 1.0          # trend/step: shift in units of amp; seasonal: fractional period change
    channels: tuple | None = None   # None = all channels


@dataclass(frozen=True)
class AnomalySpec:
    kind: str                       # spike | contextual | burst | stuck
    start: int
    duration: int = 1
    magnitude: float = 5.0          # spike: sigmas; burst: noise std in sigmas; unused by contextual/stuck
    channels: tuple | None = None


@dataclass(frozen=True)
class SynthConfig:
    T: int = 20000
    F: int = 3
    train_end: int = 6000
    period: float = 200.0
    amp: float = 1.0
    ar_phi: float = 0.6
    noise_sigma: float = 0.1
    rw_sigma: float = 0.02          # stationary std of the slow wander
    seed: int = 0
    drifts: tuple = ()
    anomalies: tuple = ()
    name: str = "synthetic"


@dataclass
class SyntheticSeries:
    name: str
    values: np.ndarray          # (T, F)
    anomaly_labels: np.ndarray  # (T,) 1 inside any injected anomaly
    drift_labels: np.ndarray    # (T,) 1 from the first drift onset to the end
    drift_phase: np.ndarray     # (T,) 0 none, 1 transition, 2 settled
    anomaly_events: list        # dicts: kind, start, end (inclusive), channels
    drift_specs: tuple
    train_end: int
    config: SynthConfig


def _ramp(t: np.ndarray, onset: int, duration: int) -> np.ndarray:
    return np.clip((t - onset) / max(duration, 1), 0.0, 1.0)


def _ar1(eps: np.ndarray, phi: float) -> np.ndarray:
    out = np.empty_like(eps)
    out[0] = eps[0]
    for i in range(1, len(eps)):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _validate(cfg: SynthConfig) -> None:
    assert 0 < cfg.train_end < cfg.T, "train_end must split the series"
    for d in cfg.drifts:
        assert d.kind in DRIFT_KINDS, f"unknown drift kind {d.kind}"
        assert d.onset >= cfg.train_end, "drift must start after the clean train region"
        assert d.duration >= 1
    evs = sorted(cfg.anomalies, key=lambda a: a.start)
    shift = int(round(cfg.period / 2))
    for a in evs:
        assert a.kind in ANOMALY_KINDS, f"unknown anomaly kind {a.kind}"
        assert a.start >= cfg.train_end, "anomalies must start after the clean train region"
        assert a.start + a.duration <= cfg.T, "anomaly runs past the end of the series"
        if a.kind == "contextual":
            assert a.start - shift >= 0, "contextual anomaly needs history half a period back"
    for p, n in zip(evs, evs[1:]):
        assert n.start >= p.start + p.duration + MIN_EVENT_GAP, "anomaly events need a gap"


def generate(cfg: SynthConfig) -> SyntheticSeries:
    _validate(cfg)
    rng = np.random.default_rng(cfg.seed)
    T, F = cfg.T, cfg.F
    t = np.arange(T, dtype=float)

    level = np.zeros((T, F))
    period = np.full((T, F), float(cfg.period))
    for d in cfg.drifts:
        chans = range(F) if d.channels is None else d.channels
        r = _ramp(t, d.onset, 1 if d.kind == "step" else d.duration)
        for c in chans:
            if d.kind in ("trend", "step"):
                level[:, c] += d.magnitude * cfg.amp * r
            else:
                period[:, c] *= 1.0 + d.magnitude * r

    # Random draws happen in a fixed order regardless of drifts, so a drifted series and its
    # control with the same seed differ only by the drift terms.
    x = np.empty((T, F))
    for c in range(F):
        phase = np.cumsum(2 * np.pi / period[:, c]) + c * np.pi / 3
        base = cfg.amp * np.sin(phase)
        noise = _ar1(rng.standard_normal(T) * cfg.noise_sigma, cfg.ar_phi)
        slow = _ar1(rng.standard_normal(T) * cfg.rw_sigma * np.sqrt(1 - 0.999 ** 2), 0.999)
        x[:, c] = level[:, c] + base + noise + slow

    sigma = x[: cfg.train_end].std(axis=0)
    base_x = x.copy()
    anomaly_labels = np.zeros(T, dtype=int)
    events = []
    shift = int(round(cfg.period / 2))
    rng_inj = np.random.default_rng(cfg.seed + 1)

    for a in sorted(cfg.anomalies, key=lambda a: a.start):
        chans = tuple(range(F)) if a.channels is None else tuple(a.channels)
        s, e = a.start, a.start + a.duration  # half-open
        for c in chans:
            if a.kind == "spike":
                x[s:e, c] += a.magnitude * sigma[c]
            elif a.kind == "contextual":
                # Normal values from half a period earlier: plausible amplitude, wrong phase
                x[s:e, c] = base_x[s - shift:e - shift, c]
            elif a.kind == "burst":
                x[s:e, c] += rng_inj.standard_normal(e - s) * a.magnitude * sigma[c]
            elif a.kind == "stuck":
                x[s:e, c] = x[s - 1, c]
        anomaly_labels[s:e] = 1
        events.append({"kind": a.kind, "start": s, "end": e - 1, "channels": list(chans)})

    idx = np.arange(T)
    phase_lab = np.zeros(T, dtype=int)
    for d in cfg.drifts:
        dur = 1 if d.kind == "step" else d.duration
        phase_lab = np.maximum(phase_lab, ((idx >= d.onset) & (idx < d.onset + dur)).astype(int))
        phase_lab = np.maximum(phase_lab, 2 * (idx >= d.onset + dur).astype(int))
    drift_labels = (phase_lab > 0).astype(int)

    return SyntheticSeries(
        name=cfg.name, values=x, anomaly_labels=anomaly_labels, drift_labels=drift_labels,
        drift_phase=phase_lab, anomaly_events=events, drift_specs=cfg.drifts,
        train_end=cfg.train_end, config=cfg,
    )


def default_anomalies() -> tuple:
    """Shared anomaly schedule across scenarios: pre-drift, transition, and settled regions."""
    return (
        AnomalySpec("spike", 6500, 2, 5.0),
        AnomalySpec("contextual", 7000, 80),
        AnomalySpec("spike", 11000, 1, 6.0),
        AnomalySpec("burst", 13500, 100, 2.5),
        AnomalySpec("contextual", 14500, 80),
        AnomalySpec("stuck", 16500, 150, channels=(0,)),
        AnomalySpec("burst", 18000, 100, 2.5),
        AnomalySpec("spike", 19500, 2, 5.0),
    )


SCENARIOS = {
    "control": (),
    "gradual_trend": (DriftSpec("trend", onset=8000, duration=4000, magnitude=3.0),),
    "seasonal_shift": (DriftSpec("seasonal", onset=8000, duration=3000, magnitude=0.3),),
    "abrupt_step": (DriftSpec("step", onset=9000, duration=1, magnitude=2.0),),
}


def make_scenario(name: str, seed: int = 0, drift_scale: float = 1.0,
                  T: int = 20000, train_end: int = 6000,
                  rw_sigma: float = 0.02) -> SyntheticSeries:
    drifts = tuple(
        DriftSpec(d.kind, d.onset, d.duration, d.magnitude * drift_scale, d.channels)
        for d in SCENARIOS[name]
    )
    cfg = SynthConfig(T=T, train_end=train_end, seed=seed, drifts=drifts,
                      anomalies=default_anomalies(), name=name, rw_sigma=rw_sigma)
    return generate(cfg)
