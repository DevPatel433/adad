"""Phase 1: run the static baselines and write results.

Protocol (see docs/evaluation_protocol.md):
  1. Split each series: fit = first fit_frac of the train split,
     calibration = remainder of the train split, test = everything after train_end.
  2. Scale with statistics from the fit split only.
  3. Fit each detector on the fit split only.
  4. Threshold = quantile of calibration scores. No test data is used.
  5. Score the test split. The oracle best-F1 threshold is reported as an upper bound only.

Usage:
  python experiments/run_baselines.py --nab_dir data/nab --smap_dir data/smap_msl --smd_dir data/smd --out results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adad.detectors import RollingZScore, WindowIsolationForest
from adad.models_torch import FrozenAutoencoder
from adad.loaders import iter_series
from adad.metrics import best_f1_threshold, event_metrics, point_adjust, point_prf
from adad.preprocess import StandardScaler

CFG = {
    "window": 64,
    "fit_frac": 0.8,       # fraction of the train split used to fit; the rest calibrates the threshold
    "quantile": 0.99,      # calibration quantile used as the alarm threshold
    "nab_train_frac": 0.15,
    "seed": 0,
}


def make_detectors(cfg):
    w, seed = cfg["window"], cfg["seed"]
    return [
        RollingZScore(window=w),
        FrozenAutoencoder(window=w, seed=seed),
        WindowIsolationForest(window=w, seed=seed),
    ]


def evaluate_series(series, cfg) -> list[dict]:
    fit_end = int(series.train_end * cfg["fit_frac"])
    scaler = StandardScaler().fit(series.values[:fit_end])
    x = scaler.transform(series.values).astype(np.float32)
    rows = []

    for det in make_detectors(cfg):
        det.fit(x[:fit_end])
        s = det.score(x)

        cal = s[fit_end:series.train_end]
        cal = cal[~np.isnan(cal)]
        thr = float(np.quantile(cal, cfg["quantile"]))

        start = max(series.train_end, det.window - 1)
        y = series.labels[start:]
        sc = s[start:]
        pred = (sc > thr).astype(int)

        _, _, point_f1 = point_prf(y, pred)
        _, _, pa_f1 = point_prf(y, point_adjust(y, pred))
        ev = event_metrics(y, pred, series.points_per_day, window=cfg["window"])
        oracle_f1, _ = best_f1_threshold(y, sc)

        rows.append({
            "dataset": series.dataset,
            "series": series.name,
            "detector": det.name,
            "threshold": thr,
            "point_f1": point_f1,
            "point_adjust_f1": pa_f1,
            "oracle_point_f1": oracle_f1,
            **ev,
        })
        print(f"  {series.dataset}/{series.name} {det.name}: point_f1={point_f1:.3f} "
              f"pa_f1={pa_f1:.3f} event_recall={ev['event_recall']:.3f} "
              f"fa_per_1k={ev['fa_per_1k_points']:.2f}")
    return rows


def write_summary(df: pd.DataFrame, path: Path, cfg: dict):
    cols = ["point_f1", "point_adjust_f1", "oracle_point_f1", "event_recall",
            "event_precision", "mean_delay", "fa_per_1k_points", "alarm_rate"]
    grouped = df.groupby(["dataset", "detector"])[cols]
    mean, std = grouped.mean(), grouped.std()
    lines = [
        "# Phase 1 baseline results",
        "",
        f"Protocol: fit_frac={cfg['fit_frac']}, threshold quantile={cfg['quantile']}, "
        f"window={cfg['window']}, seed={cfg['seed']}. Test split only.",
        "",
        "Values are mean over series (± std across series). `oracle_point_f1` uses test labels to pick "
        "the threshold and is an upper bound, not a result.",
        "",
    ]
    table = mean.copy().astype(object)
    for c in cols:
        table[c] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}"
                    for m, s in zip(mean[c], std[c])]
    table["n_series"] = df.groupby(["dataset", "detector"]).size()
    lines.append(table.to_markdown())
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nab_dir")
    ap.add_argument("--smap_dir")
    ap.add_argument("--smd_dir")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for series in iter_series(args.nab_dir, args.smap_dir, args.smd_dir, CFG["nab_train_frac"]):
        print(f"Series {series.dataset}/{series.name}: T={len(series.values)} F={series.values.shape[1]}")
        rows.extend(evaluate_series(series, CFG))

    df = pd.DataFrame(rows)
    df.to_csv(out / "baselines_per_series.csv", index=False)
    write_summary(df, out / "baselines_summary.md", CFG)
    print(f"\nWrote {out / 'baselines_per_series.csv'} and {out / 'baselines_summary.md'}")


if __name__ == "__main__":
    main()
