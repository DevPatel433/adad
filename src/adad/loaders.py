"""Loaders for NAB, SMAP/MSL (Telemanom layout) and SMD (OmniAnomaly layout).

Every loader returns a Series:
  values          (T, F) float64 raw values
  labels          (T,)   int, 1 = anomalous point
  train_end       index where the training split ends; the test split is [train_end:]
  points_per_day  sampling rate if known, else None
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Series:
    name: str
    dataset: str
    values: np.ndarray
    labels: np.ndarray
    train_end: int
    points_per_day: float | None = None
    channel_names: list[str] = field(default_factory=list)

    def __post_init__(self):
        assert self.values.ndim == 2, "values must be (T, F)"
        assert self.labels.shape[0] == self.values.shape[0], "labels/values length mismatch"
        assert 0 < self.train_end < self.values.shape[0], "train_end must split the series"


def load_nab(csv_path, labels_json, train_frac: float = 0.15) -> Series:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    ts = pd.to_datetime(df["timestamp"])
    key = f"{csv_path.parent.name}/{csv_path.name}"
    windows = json.loads(Path(labels_json).read_text()).get(key, [])

    labels = np.zeros(len(df), dtype=int)
    for start, end in windows:
        mask = ((ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))).to_numpy()
        labels[mask] = 1

    step = ts.diff().dt.total_seconds().median()
    ppd = 86400.0 / step if step and step > 0 else None
    return Series(
        name=csv_path.stem,
        dataset="NAB",
        values=df[["value"]].to_numpy(dtype=np.float64),
        labels=labels,
        train_end=max(1, int(len(df) * train_frac)),
        points_per_day=ppd,
        channel_names=["value"],
    )


def load_smap_msl(root, channel: str, spacecraft: str = "SMAP") -> Series:
    """Telemanom layout. Train and test files are concatenated into one stream.

    TODO(verify): confirm the end-index convention of anomaly_sequences against the
    Telemanom code and record it in report/data_notes.md. This loader treats [s, e] as inclusive.
    """
    root = Path(root)
    train = np.load(root / "train" / f"{channel}.npy").astype(np.float64)
    test = np.load(root / "test" / f"{channel}.npy").astype(np.float64)

    meta = pd.read_csv(root / "labeled_anomalies.csv")
    row = meta.loc[meta["chan_id"] == channel]
    if row.empty:
        raise KeyError(f"{channel} not found in labeled_anomalies.csv")
    seqs = ast.literal_eval(row.iloc[0]["anomaly_sequences"])

    test_labels = np.zeros(len(test), dtype=int)
    for s, e in seqs:
        test_labels[s:e + 1] = 1

    return Series(
        name=channel,
        dataset=spacecraft,
        values=np.vstack([train, test]),
        labels=np.concatenate([np.zeros(len(train), dtype=int), test_labels]),
        train_end=len(train),
        points_per_day=None,
        channel_names=[f"ch{i}" for i in range(train.shape[1])],
    )


def load_smd(root, machine: str) -> Series:
    root = Path(root)
    train = np.loadtxt(root / "train" / f"{machine}.txt", delimiter=",")
    test = np.loadtxt(root / "test" / f"{machine}.txt", delimiter=",")
    test_labels = np.loadtxt(root / "test_label" / f"{machine}.txt", delimiter=",", dtype=int)
    assert len(test_labels) == len(test), f"{machine}: label/test length mismatch"

    return Series(
        name=machine,
        dataset="SMD",
        values=np.vstack([train, test]),
        labels=np.concatenate([np.zeros(len(train), dtype=int), test_labels]),
        train_end=len(train),
        points_per_day=None,
        channel_names=[f"f{i}" for i in range(train.shape[1])],
    )


def list_nab_files(nab_root) -> list[Path]:
    return sorted((Path(nab_root) / "data").rglob("*.csv"))


def list_smd_machines(smd_root) -> list[str]:
    return sorted(p.stem for p in (Path(smd_root) / "test").glob("*.txt"))


def iter_series(nab_dir=None, smap_dir=None, smd_dir=None, nab_train_frac: float = 0.15):
    """Yield every series from whichever dataset directories are provided."""
    if nab_dir:
        labels_json = Path(nab_dir) / "labels" / "combined_windows.json"
        for f in list_nab_files(nab_dir):
            yield load_nab(f, labels_json, train_frac=nab_train_frac)
    if smap_dir:
        meta = pd.read_csv(Path(smap_dir) / "labeled_anomalies.csv")
        for chan, sc in zip(meta["chan_id"], meta["spacecraft"]):
            yield load_smap_msl(smap_dir, chan, spacecraft=sc)
    if smd_dir:
        for m in list_smd_machines(smd_dir):
            yield load_smd(smd_dir, m)
