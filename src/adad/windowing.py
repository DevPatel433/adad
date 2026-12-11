"""Zero-copy windowing. Window i covers rows [i, i+window) and is scored at point i+window-1,
the point where the window is fully observed in a live stream."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_view(x: np.ndarray, window: int) -> np.ndarray:
    """(T, F) -> (N, F, window) view with N = T - window + 1. No copy."""
    return sliding_window_view(x, window, axis=0)


def iter_window_batches(x: np.ndarray, window: int, batch_size: int = 512):
    """Yield (first_start_index, batch) with batch shaped (b, window, F), float32."""
    v = window_view(x, window)
    n = v.shape[0]
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        batch = np.ascontiguousarray(v[i:j].transpose(0, 2, 1), dtype=np.float32)
        yield i, batch


def window_scores_to_points(window_scores: np.ndarray, window: int, T: int) -> np.ndarray:
    """Place window scores at their endpoint. Points before the first full window are NaN."""
    pts = np.full(T, np.nan)
    pts[window - 1:] = window_scores
    return pts
