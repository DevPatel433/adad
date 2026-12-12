"""Phase 2 runner: stream one series sample by sample, record latency, and report detection quality.

Examples:
  python experiments/run_stream.py --synthetic gradual_trend --scorer pca
  python experiments/run_stream.py --smd_dir data/smd --series machine-1-1 --scorer conv --budget_ms 10
  python experiments/run_stream.py --synthetic gradual_trend --speed 2000   # paced replay, 2000 samples/s

The threshold is calibrated from the calibration region of the same pass. That region is fully
processed before the test region is scored, so test alarms match an online run with the same
frozen threshold.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adad.linear import PCAReconScorer
from adad.loaders import Series, iter_series
from adad.metrics import event_metrics, point_adjust, point_prf
from adad.preprocess import StandardScaler
from adad.streaming import StreamingDetector, StreamSimulator
from adad.synth import make_scenario

WINDOW = 64
FIT_FRAC = 0.8
QUANT = 0.99


def load_series(args) -> Series:
    if args.synthetic:
        s = make_scenario(args.synthetic, seed=args.seed)
        return Series(name=args.synthetic, dataset="synthetic", values=s.values,
                      labels=s.anomaly_labels, train_end=s.train_end)
    if not any([args.nab_dir, args.smap_dir, args.smd_dir]):
        raise SystemExit("give --synthetic or a dataset directory")
    for s in iter_series(args.nab_dir, args.smap_dir, args.smd_dir):
        if args.series is None or s.name == args.series:
            return s
    raise SystemExit(f"series {args.series!r} not found")


def build_scorer(kind: str, x_fit: np.ndarray, seed: int):
    """Returns (streaming_scorer, batch_scorer). The batch scorer is used only for the equivalence check."""
    if kind == "pca":
        sc = PCAReconScorer(window=WINDOW, rank=8, seed=seed).fit(x_fit)
        return sc, sc
    if kind == "conv":
        from adad.models_torch import FrozenAutoencoder, TorchWindowScorer
        fa = FrozenAutoencoder(window=WINDOW, arch="conv", seed=seed).fit(x_fit)
        return TorchWindowScorer(fa.model, WINDOW, x_fit.shape[1]), fa
    raise ValueError(kind)


def environment() -> dict:
    env = {"platform": platform.platform(), "python": platform.python_version(),
           "numpy": np.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
        env["torch_threads"] = torch.get_num_threads()
    except ImportError:
        env["torch"] = "not installed"
    return env


def fmt_latency(name: str, s: dict, budget: float) -> str:
    ok = "yes" if s["p99_ms"] <= budget else "no"
    return (f"| {name} | {s['n']} | {s['p50_ms']:.4f} | {s['p99_ms']:.4f} | {s['max_ms']:.4f} | "
            f"{s['mean_ms']:.4f} | {s['frac_over_budget']:.4f} | {ok} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", help="scenario name from adad.synth (no data download needed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nab_dir")
    ap.add_argument("--smap_dir")
    ap.add_argument("--smd_dir")
    ap.add_argument("--series", help="exact series name for dataset runs")
    ap.add_argument("--scorer", choices=["pca", "conv"], default="pca")
    ap.add_argument("--budget_ms", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=None, help="samples per second; omit for as-fast-as-possible")
    ap.add_argument("--out", default="results/stream")
    args = ap.parse_args()

    series = load_series(args)
    T, F = series.values.shape
    fit_end = max(WINDOW, int(series.train_end * FIT_FRAC))

    scaler = StandardScaler().fit(series.values[:fit_end])
    x_scaled = scaler.transform(series.values).astype(np.float32)
    scorer, batch_scorer = build_scorer(args.scorer, x_scaled[:fit_end], args.seed)

    det = StreamingDetector(scorer, WINDOW, F, scaler.mean_, scaler.std_, budget_ms=args.budget_ms)
    sim = StreamSimulator(series.values, speed=args.speed)
    scores = np.full(T, np.nan)
    t0 = time.perf_counter()
    for i, _, sample in sim:
        scores[i] = det.step(sample)
    wall = time.perf_counter() - t0

    cal = scores[fit_end:series.train_end]
    cal = cal[~np.isnan(cal)]
    thr = float(np.quantile(cal, QUANT))

    y = series.labels[series.train_end:]
    sc = scores[series.train_end:]
    pred = (sc > thr).astype(int)
    _, _, f1 = point_prf(y, pred)
    _, _, pa_f1 = point_prf(y, point_adjust(y, pred))
    ev = event_metrics(y, pred, series.points_per_day, window=WINDOW)

    valid = ~np.isnan(scores)
    batch = batch_scorer.score(x_scaled)
    max_diff = float(np.max(np.abs(scores[valid] - batch[valid])))

    ms, st = det.model_latency.summary(), det.step_latency.summary()
    mode = "as fast as possible" if args.speed is None else f"paced at {args.speed:g} samples/s"
    ring_bytes = det.ring.buf.nbytes + det.win.nbytes
    lat_bytes = det.model_latency.ring.nbytes + det.step_latency.ring.nbytes

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(json.dumps({
        "series": series.name, "dataset": series.dataset, "scorer": args.scorer,
        "model_latency": ms, "step_latency": st, "threshold": thr,
        "test": {"point_f1": f1, "point_adjust_f1": pa_f1, **ev},
        "stream_vs_batch_max_abs_diff": max_diff, "wall_s": wall, "mode": mode,
        "environment": environment(),
    }, indent=2, default=float))
    pd.DataFrame({"index": np.arange(series.train_end, T), "score": sc, "alarm": pred,
                  "label": y}).to_csv(out / "test_scores.csv", index=False)

    report = [
        f"# Phase 2 latency report: {series.dataset}/{series.name}",
        "",
        f"- Scorer: `{args.scorer}`, window {WINDOW}, features {F}, samples {T}",
        f"- Feed: {mode}; wall time {wall:.2f} s",
        f"- Latency budget: {args.budget_ms} ms per window (p99 must be within budget)",
        f"- Environment: {json.dumps(environment())}",
        "",
        "## Latency",
        "",
        "| Measure | n | p50 ms | p99 ms | max ms | mean ms | frac over budget | p99 within budget |",
        "|---|---|---|---|---|---|---|---|",
        fmt_latency("scoring call (model only)", ms, args.budget_ms),
        fmt_latency("full step (scale, push, fill, score)", st, args.budget_ms),
        "",
        "## Memory (fixed at construction, does not grow with stream length)",
        "",
        f"- Ring window and scoring buffer: {ring_bytes} bytes",
        f"- Latency rings: {lat_bytes} bytes",
        "",
        "## Detection quality (test split, Phase 1 protocol)",
        "",
        f"- Threshold (0.99 quantile of calibration scores): {thr:.4f}",
        f"- point F1 {f1:.3f}, point-adjust F1 {pa_f1:.3f}",
        f"- event recall {ev['event_recall']:.3f}, event precision {ev['event_precision']:.3f}",
        f"- mean detection delay {ev['mean_delay']:.1f} points, false alarms per 1k points {ev['fa_per_1k_points']:.2f}",
        "",
        "## Correctness",
        "",
        f"- Max |stream score - batch score| over all scored points: {max_diff:.2e}",
        "",
        "Measured on the machine above. These numbers describe this environment, not the target hardware. "
        "Re-run on the deployment hardware before quoting latency.",
    ]
    (out / "latency_report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nWrote {out / 'latency_report.md'}")


if __name__ == "__main__":
    main()
