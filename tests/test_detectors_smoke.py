"""Smoke test: every detector fits and scores synthetic data with the right shape and alignment."""
import numpy as np
import pytest

from adad.detectors import RollingZScore, WindowIsolationForest


def _synthetic(T=600, F=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    x = np.stack([np.sin(2 * np.pi * t / 50 + f) for f in range(F)], axis=1)
    x += 0.05 * rng.standard_normal((T, F))
    return x.astype(np.float32)


def test_numpy_detectors_shape_and_nan_prefix():
    x = _synthetic()
    w = 32
    for det in [RollingZScore(window=w), WindowIsolationForest(window=w, n_estimators=20, max_windows=300)]:
        det.fit(x[:400])
        s = det.score(x)
        assert s.shape == (len(x),), det.name
        assert np.isnan(s[: w - 1]).all(), det.name
        assert np.isfinite(s[w - 1:]).all(), det.name


def test_torch_autoencoder_smoke():
    pytest.importorskip("torch")
    from adad.models_torch import FrozenAutoencoder
    x = _synthetic()
    w = 32
    for arch in ("mlp", "conv"):
        det = FrozenAutoencoder(window=w, arch=arch, epochs=1, max_windows=200, hidden=16, latent=4,
                                channels=(8, 8))
        det.fit(x[:400])
        s = det.score(x)
        assert s.shape == (len(x),)
        assert np.isnan(s[: w - 1]).all()
        assert np.isfinite(s[w - 1:]).all()
