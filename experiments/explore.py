"""Phase 0: summarize every series and plot the first channels with anomaly shading.

Usage:
  python experiments/explore.py --nab_dir data/nab --smap_dir data/smap_msl --smd_dir data/smd --out report/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adad.loaders import iter_series
from adad.metrics import segments


def summarize(s) -> dict:
    test_labels = s.labels[s.train_end:]
    ev = segments(test_labels)
    lens = [e - st + 1 for st, e in ev]
    return {
        "dataset": s.dataset,
        "series": s.name,
        "T": len(s.values),
        "features": s.values.shape[1],
        "train_end": s.train_end,
        "train_anom_points": int(s.labels[:s.train_end].sum()),
        "test_anom_frac": round(float(test_labels.mean()), 4),
        "test_events": len(ev),
        "median_event_len": float(np.median(lens)) if lens else float("nan"),
        "points_per_day": s.points_per_day,
    }


def plot(s, out: Path, max_channels: int = 3):
    f = min(max_channels, s.values.shape[1])
    fig, axes = plt.subplots(f, 1, figsize=(12, 2.2 * f), sharex=True, squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        ax.plot(s.values[:, i], lw=0.6)
        for st, e in segments(s.labels):
            ax.axvspan(st, e + 1, color="red", alpha=0.2)
        ax.axvline(s.train_end, color="k", ls="--", lw=0.8)
        ax.set_ylabel(s.channel_names[i] if i < len(s.channel_names) else f"f{i}")
    fig.suptitle(f"{s.dataset}: {s.name} (red = labeled anomaly, dashed = train/test split)")
    fig.tight_layout()
    safe = f"{s.dataset}_{s.name}".replace("/", "_")
    fig.savefig(out / f"{safe}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nab_dir")
    ap.add_argument("--smap_dir")
    ap.add_argument("--smd_dir")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--plot_limit", type=int, default=6, help="max series to plot")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(iter_series(args.nab_dir, args.smap_dir, args.smd_dir)):
        rows.append(summarize(s))
        if i < args.plot_limit:
            plot(s, out)

    df = pd.DataFrame(rows)
    df.to_csv(out.parent / "data_summary.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {len(df)} summaries to {out.parent / 'data_summary.csv'} and figures to {out}")


if __name__ == "__main__":
    main()
