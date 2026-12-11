"""Trainable tied linear autoencoder for Phase 4 (numpy only).

A window is flattened to v (length D = window * n_feat). With centered vc = v - mu and W of
shape (D, k), the residual is e = (I - W W^T) vc and the score is ||e||^2 / D.

Training is SGD on the mean score over a batch, followed by a QR retraction, so the columns of W
stay orthonormal. A step moves the subspace, and its scale is fixed.
"""
from __future__ import annotations

import numpy as np

from .linear import PCAReconScorer


class LinearAE:
    def __init__(self, mu, W, window: int, n_feat: int):
        self.mu = np.array(mu, dtype=np.float64)
        self.W = np.array(W, dtype=np.float64)
        self.window = window
        self.F = n_feat
        self.D, self.k = self.W.shape
        assert self.D == window * n_feat, "W rows must equal window * n_feat"

    @classmethod
    def from_pca(cls, pca: PCAReconScorer, n_feat: int) -> "LinearAE":
        return cls(pca.mu, pca.V, pca.window, n_feat)

    def _resid(self, V: np.ndarray):
        Vc = V - self.mu
        U = Vc @ self.W
        E = Vc - U @ self.W.T
        return Vc, U, E

    def score_batch(self, windows: np.ndarray):
        """windows: (N, window, F). Returns (score (N,), per-channel error (N, F))."""
        N = windows.shape[0]
        V = windows.reshape(N, -1).astype(np.float64)
        _, _, E = self._resid(V)
        score = (E * E).sum(axis=1) / self.D
        ch = (E * E).reshape(N, self.window, self.F).mean(axis=1)
        return score, ch

    def score_window(self, win: np.ndarray):
        s, ch = self.score_batch(win[None])
        return float(s[0]), ch[0]

    def loss_and_grads(self, windows: np.ndarray):
        N = windows.shape[0]
        V = windows.reshape(N, -1).astype(np.float64)
        Vc, U, E = self._resid(V)
        loss = float((E * E).sum() / (N * self.D))
        s = -2.0 / (N * self.D)
        gW = s * (E.T @ U + Vc.T @ (E @ self.W))
        Es = E.sum(axis=0)
        gmu = s * (Es - self.W @ (self.W.T @ Es))
        return loss, gW, gmu

    def sgd_step(self, windows: np.ndarray, lr: float, clip: float):
        """One clipped SGD step on the batch, then a QR retraction. Returns (loss, grad_norm)."""
        loss, gW, gmu = self.loss_and_grads(windows)
        norm = float(np.sqrt((gW * gW).sum() + (gmu * gmu).sum()))
        if norm > clip:
            gW = gW * (clip / norm)
            gmu = gmu * (clip / norm)
        self.W = self.W - lr * gW
        self.mu = self.mu - lr * gmu
        self.W, _ = np.linalg.qr(self.W)
        return loss, norm
