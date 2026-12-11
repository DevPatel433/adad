import numpy as np


class StandardScaler:
    """Per-channel standardization. Always call fit() on the fit split only."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)  # guard constant channels
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_
