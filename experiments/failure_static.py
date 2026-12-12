"""Phase 3 failure documentation: run static detectors through the controlled generator.

Static here means fitted once on the clean train region, then frozen. Threshold = 0.99 quantile of
clean calibration scores (last 20% of the train region). Nothing is updated after the train region.

Outputs:
  report/figures/failure_<scenario>.png   detailed panel for one scenario, one seed
  report/figures/failure_grid.png         all scenarios, both detectors
  results/failure/static_failure.md       table, mean ± std over seeds
  results/failure/static_failure.csv      per-run rows
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adad.detectors import RollingZScore
from adad.linear import PCAReconScorer
from adad.metrics import contaminated_mask, segments
from adad.preprocess import StandardScaler
from adad.synth import ANOMALY_KINDS, SCENARIOS, make_scenario

WINDOW = 64
FIT_FRAC = 0.5   # longer calibration (3000 points) than Phase 1; see docs/evaluation_protocol.md
QUANT = 0.99


def run_static(series, seed: int) -> dict:
    fit_end = int(series.train_end * FIT_FRAC)
    scaler = StandardScaler().fit(series.values[:fit_end])
    x = scaler.transform(series.values).astype(np.float32)
    detectors = {
        "static_zscore": RollingZScore(WINDOW),
        "static_pca": PCAReconScorer(WINDOW, rank=8, seed=seed).fit(x[:fit_end]),
    }
    out = {}
    for name, det in detectors.items():
        s = det.score(x)
        cal = s[fit_end:series.train_end]
        cal = cal[~np.isnan(cal)]
        out[name] = (s, float(np.quantile(cal, QUANT)))
    return out


def analyze(series, s: np.ndarray, thr: float) -> dict:
    T = len(s)
    idx = np.arange(T)
    alarm = np.nan_to_num(s, nan=-np.inf) > thr
    anom, phase = series.anomaly_labels, series.drift_phase
    onset = min((d.onset for d in series.drift_specs), default=None)

    ctx = contaminated_mask(anom, WINDOW)  # windows that overlap an anomaly
    fa_segs = [(a, b) for a, b in segments(alarm & ~ctx) if a >= series.train_end]  # test split only
    fa_pre = sum(1 for a, _ in fa_segs if phase[a] == 0)
    fa_trans = sum(1 for a, _ in fa_segs if phase[a] == 1)
    fa_settled = sum(1 for a, _ in fa_segs if phase[a] == 2)
    first_fa = next((a for a, _ in fa_segs if onset is not None and a >= onset), None)

    clean_pre = (phase == 0) & ~ctx & (idx >= series.train_end)
    clean_settled = (phase == 2) & ~ctx
    row = {
        "clean_pre_alarm_rate": float(alarm[clean_pre].mean()) if clean_pre.any() else np.nan,
        "clean_settled_alarm_rate": float(alarm[clean_settled].mean()) if clean_settled.any() else np.nan,
        "fa_segments_pre_drift": fa_pre,
        "fa_segments_transition": fa_trans,
        "fa_segments_settled": fa_settled,
        "first_fa_after_onset": (first_fa - onset) if first_fa is not None else np.nan,
    }
    missed = []
    for k in ANOMALY_KINDS:
        evs = [e for e in series.anomaly_events if e["kind"] == k]
        hit = sum(1 for e in evs if alarm[e["start"]:e["end"] + 1].any())
        row[f"recall_{k}"] = hit / len(evs) if evs else np.nan
    for e in series.anomaly_events:
        if not alarm[e["start"]:e["end"] + 1].any():
            missed.append(f"{e['kind']}@{e['start']}")
    row["missed_events"] = ", ".join(missed) if missed else "none"
    return row


def shade(ax, series):
    for e in series.anomaly_events:
        ax.axvspan(e["start"], e["end"] + 1, color="red", alpha=0.25, lw=0)
    for d in series.drift_specs:
        dur = 1 if d.kind == "step" else d.duration
        ax.axvspan(d.onset, d.onset + dur, color="orange", alpha=0.15, lw=0)
        ax.axvline(d.onset + dur, color="tab:blue", ls=":", lw=0.8)
    ax.axvline(series.train_end, color="k", ls="--", lw=0.6)


def plot_score(ax, s, thr, series, title):
    shade(ax, series)
    ax.plot(s, lw=0.5, color="0.3")
    alarm = np.nan_to_num(s, nan=-np.inf) > thr
    ax.plot(np.flatnonzero(alarm), s[alarm], ".", ms=1.5, color="tab:red")
    ax.axhline(thr, color="k", lw=0.8, ls="--")
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_ylabel("score")


def plot_detail(series, results, path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 1]})
    ax = axes[0]
    shade(ax, series)
    ax.plot(series.values[:, 0], lw=0.5, color="0.2")
    ax.set_title(f"{series.name}, seed {series.config.seed}, channel 0. "
                 "Orange = drift transition, blue dotted = settled, red = anomaly", fontsize=9, loc="left")
    ax.set_ylabel("value")
    for ax, name in zip(axes[1:], ["static_zscore", "static_pca"]):
        s, thr = results[name]
        plot_score(ax, s, thr, series, f"{name}: score (red = alarm), dashed line = threshold")
    axes[-1].set_xlabel("sample index")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_grid(runs: dict, path: Path):
    names = list(SCENARIOS)
    fig, axes = plt.subplots(len(names), 2, figsize=(14, 2.3 * len(names)), sharex=True)
    for r, name in enumerate(names):
        series, results = runs[name]
        for c, det in enumerate(["static_zscore", "static_pca"]):
            s, thr = results[det]
            plot_score(axes[r, c], s, thr, series, f"{name} | {det}")
    axes[-1, 0].set_xlabel("sample index")
    axes[-1, 1].set_xlabel("sample index")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in df.columns if c not in ("scenario", "drift_scale", "seed", "detector", "missed_events")]
    g = df.groupby(["scenario", "drift_scale", "detector"])[metrics]
    mean, std = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for c in metrics:
        out[c] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}" for m, s in zip(mean[c], std[c])]
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--figdir", default="report/figures")
    ap.add_argument("--out", default="results/failure")
    args = ap.parse_args()

    figdir, out = Path(args.figdir), Path(args.out)
    figdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    cases = [(name, 1.0) for name in SCENARIOS] + [
        (name, scale) for name in ("gradual_trend", "abrupt_step") for scale in (0.5, 2.0)
    ]
    grid_runs = {}
    for name, scale in cases:
        for seed in range(args.seeds):
            series = make_scenario(name, seed=seed, drift_scale=scale)
            results = run_static(series, seed)
            if scale == 1.0 and seed == 0:
                grid_runs[name] = (series, results)
                if name == "gradual_trend":
                    plot_detail(series, results, figdir / "failure_gradual_trend.png")
            for det, (s, thr) in results.items():
                row = {"scenario": name, "drift_scale": scale, "seed": seed, "detector": det,
                       "threshold": thr, **analyze(series, s, thr)}
                rows.append(row)
        print(f"done {name} scale={scale}")

    plot_grid(grid_runs, figdir / "failure_grid.png")
    df = pd.DataFrame(rows)
    df.to_csv(out / "static_failure.csv", index=False)

    main_df = df[df.drift_scale == 1.0]
    lines = [
        "# Phase 3: how static detectors fail under controlled drift",
        "",
        f"{args.seeds} seeds per cell, mean ± std. Threshold = 0.99 quantile of clean calibration scores.",
        "",
        "Columns: clean_pre / clean_settled alarm rate = fraction of anomaly-free points alarmed "
        "before and after the drift (ideal: about 0.01; excludes windows that overlap an anomaly). fa_segments_* = false-alarm segments in each drift phase. "
        "first_fa_after_onset = samples from drift onset to the first false alarm. recall_* = event recall "
        "by anomaly type.",
        "",
        "## Scenarios (drift scale 1.0)",
        "",
        aggregate(main_df).to_markdown(index=False),
        "",
        "## Dose-response: drift scale 0.5, 1.0, 2.0",
        "",
        aggregate(df[df.scenario.isin(["gradual_trend", "abrupt_step"])]).to_markdown(index=False),
        "",
        "## Missed events per run (scale 1.0, seed 0)",
        "",
    ]
    for _, r in main_df[main_df.seed == 0].iterrows():
        lines.append(f"- {r.scenario} / {r.detector}: missed = {r.missed_events}")
    (out / "static_failure.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out / 'static_failure.md'}, {figdir / 'failure_gradual_trend.png'}, {figdir / 'failure_grid.png'}")


if __name__ == "__main__":
    main()
