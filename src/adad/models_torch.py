"""Torch models for Phases 1 and 2. Importing this module requires torch.

FrozenAutoencoder  trained once on the fit split, then frozen.
                   arch="mlp"  Phase 1 baseline.
                   arch="conv" strided temporal convolutional autoencoder, the Phase 2 scoring model.
TorchWindowScorer  batch-size-1 scorer with a preallocated input tensor for the streaming path.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .detectors import Detector
from .windowing import iter_window_batches, window_scores_to_points, window_view


class _AE(nn.Module):
    def __init__(self, window: int, n_feat: int, hidden: int, latent: int):
        super().__init__()
        self.window, self.n_feat = window, n_feat
        d = window * n_feat
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, latent), nn.ReLU(),
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        return self.net(x.reshape(b, -1)).reshape(b, self.window, self.n_feat)


class _ConvAE(nn.Module):
    """Input (B, W, F), output (B, W, F). Two stride-2 convolutions, a latent bottleneck, and
    two transposed convolutions. Requires W divisible by 4."""

    def __init__(self, window: int, n_feat: int, channels=(32, 64), latent: int = 16):
        super().__init__()
        assert window % 4 == 0, "window must be divisible by 4"
        self.window, self.n_feat = window, n_feat
        c1, c2 = channels
        self.c2 = c2
        self.enc = nn.Sequential(
            nn.Conv1d(n_feat, c1, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2), nn.GELU(),
        )
        self.to_latent = nn.Linear(c2 * (window // 4), latent)
        self.from_latent = nn.Linear(latent, c2 * (window // 4))
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(c2, c1, kernel_size=4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(c1, n_feat, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.enc(x.transpose(1, 2))                       # (B, c2, W/4)
        z = self.to_latent(h.reshape(b, -1))
        h = self.from_latent(z).reshape(b, self.c2, self.window // 4)
        return self.dec(h).transpose(1, 2)                    # (B, W, F)


class FrozenAutoencoder(Detector):
    def __init__(self, window: int = 64, arch: str = "mlp", hidden: int = 128, latent: int = 16,
                 channels=(32, 64), epochs: int = 15, lr: float = 1e-3, batch_size: int = 256,
                 max_windows: int = 20000, seed: int = 0):
        super().__init__(window)
        if arch not in ("mlp", "conv"):
            raise ValueError(f"unknown arch {arch!r}")
        self.arch = arch
        self.name = "frozen_ae" if arch == "mlp" else "frozen_conv_ae"
        self.hidden, self.latent, self.channels = hidden, latent, channels
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.max_windows, self.seed = max_windows, seed
        self.model: nn.Module | None = None

    def _build(self, n_feat: int) -> nn.Module:
        if self.arch == "mlp":
            return _AE(self.window, n_feat, self.hidden, self.latent)
        return _ConvAE(self.window, n_feat, self.channels, self.latent)

    def fit(self, x_fit: np.ndarray) -> "FrozenAutoencoder":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n = x_fit.shape[0] - self.window + 1
        k = min(self.max_windows, n)
        starts = np.sort(rng.choice(n, size=k, replace=False))
        v = window_view(x_fit, self.window)
        data = torch.from_numpy(np.ascontiguousarray(v[starts].transpose(0, 2, 1), dtype=np.float32))

        self.model = self._build(x_fit.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(k)
            for i in range(0, k, self.batch_size):
                b = data[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.model(b), b)
                loss.backward()
                opt.step()
        self.model.eval()
        return self

    @torch.inference_mode()
    def score(self, x: np.ndarray) -> np.ndarray:
        scores = []
        for _, batch in iter_window_batches(x, self.window, batch_size=1024):
            b = torch.from_numpy(batch)
            scores.append(((self.model(b) - b) ** 2).mean(dim=(1, 2)).numpy())
        return window_scores_to_points(np.concatenate(scores), self.window, x.shape[0])


class TorchWindowScorer:
    """Streaming scorer: one window at a time, batch size 1, preallocated input buffer."""

    name = "torch_window_scorer"

    def __init__(self, model: nn.Module, window: int, n_feat: int):
        self.model = model.eval()
        self._in_np = np.zeros((1, window, n_feat), dtype=np.float32)
        self._in = torch.from_numpy(self._in_np)  # shares memory with _in_np

    @torch.inference_mode()
    def score_window(self, win: np.ndarray) -> float:
        np.copyto(self._in_np[0], win)
        recon = self.model(self._in)
        return float(((recon - self._in) ** 2).mean())
