"""Static detectors (numpy and sklearn only).

All detectors receive standardized data (scaler fit on the fit split) and return point-aligned
scores of length T, with NaN for the first window-1 points. Higher score = more anomalous.
fit() sees only the fit split. Torch models live in models_torch.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .windowing import window_scores_to_points, window_view


class Detector:
    name = "base"

    def __init__(self, window: int = 64):
        self.window = window

    def fit(self, x_fit: np.ndarray) -> "Detector":
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RollingZScore(Detector):
    """Static baseline. Nothing is learned beyond the scaler. Score = rolling mean over the
    window of the max absolute standardized value across channels."""

    name = "static_zscore"

    def score(self, x: np.ndarray) -> np.ndarray:
        z = np.abs(x).max(axis=1)
        return pd.Series(z).rolling(self.window).mean().to_numpy()


class WindowIsolationForest(Detector):
    """Isolation Forest over per-window summary features (mean, std, min, max per channel)."""

    name = "isolation_forest"

    def __init__(self, window: int = 64, n_estimators: int = 200, max_samples: int = 4096,
                 max_windows: int = 20000, seed: int = 0):
        super().__init__(window)
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.max_windows, self.seed = max_windows, seed
        self.forest: IsolationForest | None = None

    def _features(self, x: np.ndarray) -> np.ndarray:
        v = window_view(x, self.window)
        return np.concatenate([v.mean(-1), v.std(-1), v.min(-1), v.max(-1)], axis=1)

    def fit(self, x_fit: np.ndarray) -> "WindowIsolationForest":
        feats = self._features(x_fit)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(feats), size=min(self.max_windows, len(feats)), replace=False)
        self.forest = IsolationForest(
            n_estimators=self.n_estimators, max_samples=self.max_samples, random_state=self.seed
        ).fit(feats[idx])
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        s = -self.forest.score_samples(self._features(x))  # score_samples: higher = more normal
        return window_scores_to_points(s, self.window, x.shape[0])
