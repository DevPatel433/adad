"""Frozen linear autoencoder: rank-k PCA on flattened windows. Numpy only, so the streaming
pipeline and the drift experiments run without torch. Score = mean squared reconstruction error."""
from __future__ import annotations

import numpy as np

from .windowing import iter_window_batches, window_scores_to_points, window_view


class PCAReconScorer:
    name = "frozen_pca"

    def __init__(self, window: int = 64, rank: int = 8, max_windows: int = 4000, seed: int = 0):
        self.window, self.rank = window, rank
        self.max_windows, self.seed = max_windows, seed
        self.mu: np.ndarray | None = None
        self.V: np.ndarray | None = None  # (D, k), orthonormal columns

    def fit(self, x_fit: np.ndarray) -> "PCAReconScorer":
        v = window_view(x_fit, self.window)  # (N, F, W)
        n = v.shape[0]
        rng = np.random.default_rng(self.seed)
        idx = np.sort(rng.choice(n, size=min(self.max_windows, n), replace=False))
        return self.fit_windows(np.ascontiguousarray(v[idx].transpose(0, 2, 1)))

    def fit_windows(self, windows: np.ndarray) -> "PCAReconScorer":
        """Fit from an explicit set of windows (N, window, F). Used for refits on selected windows."""
        m = windows.reshape(len(windows), -1).astype(np.float64)
        mu = m.mean(axis=0)
        _, _, vt = np.linalg.svd(m - mu, full_matrices=False)
        k = min(self.rank, vt.shape[0])
        self.mu = mu.astype(np.float32)
        self.V = vt[:k].T.astype(np.float32)
        return self

    def score_window(self, win: np.ndarray) -> float:
        """win: (window, F) float32, chronological order. Matches the batch path exactly."""
        v = win.reshape(-1) - self.mu
        d = v - self.V @ (self.V.T @ v)
        return float(d @ d) / d.size

    def score(self, x: np.ndarray) -> np.ndarray:
        scores = []
        for _, batch in iter_window_batches(x, self.window, batch_size=1024):
            v = batch.reshape(len(batch), -1) - self.mu
            d = v - (v @ self.V) @ self.V.T
            scores.append((d * d).sum(axis=1) / d.shape[1])
        return window_scores_to_points(np.concatenate(scores), self.window, len(x))
