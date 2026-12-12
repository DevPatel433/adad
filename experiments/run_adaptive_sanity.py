"""Phase 4 sanity check: adaptive detector vs static, naive periodic retraining, and a naive online learner.

Methods
  static          PCA fitted once on the fit split, threshold frozen at calibration
  naive_periodic  PCA refit every `period` samples on the last `tail` windows, no gating, all windows in threshold
  naive_online    the adaptive detector with every safeguard switched off (updates on every window)
  adaptive        full method
  thr_only        adaptive threshold and drift confirmation, but the model is never updated

Splits follow Phase 3: fit = first 50% of the train region, calibration = second 50%, test = after train_end.

Usage:
  python experiments/run_adaptive_sanity.py --seeds 0 1 2 --out results/adaptive
  python experiments/run_adaptive_sanity.py --seeds 10 11 --scenarios gradual_trend control --out results/tuning
"""
import argparse
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adad.adaptive import AdaptiveConfig, AdaptiveDetector, AdaptiveQuantileThreshold
from adad.drift_eval import analyze_alarms, poisoning_rate
from adad.linear import PCAReconScorer
from adad.linear_ae import LinearAE
from adad.metrics import contaminated_mask
from adad.preprocess import StandardScaler
from adad.streaming import RingWindow
from adad.synth import SCENARIOS, make_scenario

W = 64
RANK = 8
FIT_FRAC = 0.5
Q = 0.99


def prepare(series):
    fit_end = int(series.train_end * FIT_FRAC)
    scaler = StandardScaler().fit(series.values[:fit_end])
    x = scaler.transform(series.values).astype(np.float32)
    pca = PCAReconScorer(W, RANK, seed=0).fit(x[:fit_end])
    return fit_end, scaler, x, pca


def run_static(series, fit_end, x, pca):
    s = pca.score(x)
    cal = s[fit_end:series.train_end]
    thr = np.quantile(cal[~np.isnan(cal)], Q)
    alarm = np.nan_to_num(s, nan=-np.inf) > thr
    return alarm, [], None


def run_naive_periodic(series, scaler, fit_end, x, pca, period=2000, tail=4000):
    T = len(series.values)
    ring = RingWindow(W, series.values.shape[1])
    win = np.zeros((W, series.values.shape[1]), np.float32)
    thr = AdaptiveQuantileThreshold(2000, Q, 50)
    cal_s = pca.score(x)[fit_end:series.train_end]
    thr.reset(cal_s[~np.isnan(cal_s)])
    buf = deque(maxlen=tail + W - 1)
    for v in x[series.train_end - (tail + W - 1):series.train_end]:
        buf.append(v)
    alarm = np.zeros(T, dtype=bool)
    used, last = [], series.train_end
    for t in range(series.train_end, T):
        ring.push(x[t])
        buf.append(x[t])
        if not ring.full:
            continue
        ring.fill(win)
        s = pca.score_window(win)
        alarm[t] = s > thr.threshold
        thr.add(s)
        if t - last >= period:
            pca = PCAReconScorer(W, RANK, seed=0).fit(np.asarray(buf, dtype=np.float32))
            used.extend(range(t - tail + 1, t + 1))
            last = t
    return alarm, used, pca


def run_adaptive(series, scaler, fit_end, x, pca, **overrides):
    cfg = AdaptiveConfig(**overrides)
    F = series.values.shape[1]
    model = LinearAE.from_pca(pca, F)
    det = AdaptiveDetector(cfg, scaler.mean_, scaler.std_, F)
    det.initialize(model, x[fit_end:series.train_end])
    det.warm(series.values[series.train_end - W + 1:series.train_end])
    T = len(series.values)
    alarm = np.zeros(T, dtype=bool)
    used, outs = [], []
    for t in range(series.train_end, T):
        out = det.step(series.values[t], t)
        outs.append(out)
        alarm[t] = bool(out.alarm)
        used.extend(out.updated)
    return alarm, used, det, outs


METHODS = {
    "static": dict(),
    "naive_periodic": dict(),
    "naive_online": dict(use_quarantine=False, use_drift_confirm=False, use_replay=False, use_rate_limit=False),
    "adaptive": dict(),
    "thr_only": dict(adapt_model=False),
}


def run_all(scenario, seed, lr=None):
    series = make_scenario(scenario, seed=seed)
    fit_end, scaler, x, pca = prepare(series)
    ctx = contaminated_mask(series.anomaly_labels, W)
    extra = {} if lr is None else {"lr": lr}
    rows, traces = [], {}

    def record(name, alarm, used, extra_info=None):
        row = {"scenario": scenario, "seed": seed, "method": name}
        row.update(analyze_alarms(series, alarm, W))
        row["poisoning_rate"] = poisoning_rate(used, ctx, series.train_end)
        row.update(extra_info or {})
        rows.append(row)

    a, u, _ = run_static(series, fit_end, x, pca)
    record("static", a, u)
    traces["static"] = None

    a, u, _ = run_naive_periodic(series, scaler, fit_end, x, pca)
    record("naive_periodic", a, u)

    for name in ["naive_online", "adaptive", "thr_only"]:
        a, u, det, outs = run_adaptive(series, scaler, fit_end, x, pca, **{**METHODS[name], **extra})
        confirms = [e for e in det.events]
        onset = min((d.onset for d in series.drift_specs), default=None)
        before = sum(1 for c in confirms if onset is None or c["t"] < onset)
        after = len(confirms) - before
        info = {"n_confirms": len(confirms), "n_confirm_before_onset": before, "n_confirm_after_onset": after,
                "n_resets": det.n_resets, "n_updates": det.n_updates,
                "first_confirm_delay": (next(c["t"] for c in confirms if onset is None or c["t"] >= onset) - onset)
                if (onset is not None and after) else np.nan,
                "step_p99_ms": det.latency.summary()["p99_ms"]}
        record(name, a, u, info)
        if name == "adaptive":
            traces["adaptive"] = (np.array([o.score for o in outs]), np.array([o.threshold for o in outs]), confirms)
    return rows, series, traces


def figure(series, traces, path: Path, title: str):
    s_static = None
    fit_end, scaler, x, pca = prepare(series)
    s_static = pca.score(x)
    thr_static = np.quantile(s_static[fit_end:series.train_end][~np.isnan(s_static[fit_end:series.train_end])], Q)
    sc, th, confirms = traces["adaptive"]
    T = len(series.values)
    t = np.arange(series.train_end, T)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, (name, score, thr) in zip(axes, [
        ("static PCA (frozen)", s_static[series.train_end:], np.full(T - series.train_end, thr_static)),
        ("adaptive", sc, th),
    ]):
        ax.plot(t, score, lw=0.5, color="0.3")
        ax.plot(t, thr, color="k", lw=0.9, ls="--", label="threshold")
        alarm = score > thr
        ax.plot(t[alarm], score[alarm], ".", ms=1.5, color="tab:red")
        for e in series.anomaly_events:
            ax.axvspan(e["start"], e["end"] + 1, color="red", alpha=0.2, lw=0)
        for d in series.drift_specs:
            dur = 1 if d.kind == "step" else d.duration
            ax.axvspan(d.onset, d.onset + dur, color="orange", alpha=0.12, lw=0)
        ax.set_title(f"{name}: score, threshold, alarms (red). {title}", fontsize=9, loc="left")
        ax.set_ylabel("score")
        ax.set_ylim(0, np.nanquantile(score, 0.995) * 1.3)
    for c in confirms:
        axes[1].axvline(c["t"], color="tab:green", lw=1.2)
    axes[1].set_xlabel("sample index (green = confirmed drift)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def aggregate(df):
    metrics = ["clean_pre_alarm_rate", "clean_settled_alarm_rate", "fa_segments", "first_fa_after_onset",
               "recovery_after_onset", "recall_spike", "recall_contextual", "recall_burst", "recall_stuck",
               "poisoning_rate"]
    g = df.groupby(["scenario", "method"])[metrics]
    m, s = g.mean(), g.std()
    out = pd.DataFrame(index=m.index)
    for c in metrics:
        out[c] = [f"{a:.3f} ± {b:.3f}" if pd.notna(b) else f"{a:.3f}" for a, b in zip(m[c], s[c])]
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default="results/adaptive")
    ap.add_argument("--figdir", default="report/figures")
    args = ap.parse_args()
    out, figdir = Path(args.out), Path(args.figdir)
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sc in args.scenarios:
        for seed in args.seeds:
            r, series, traces = run_all(sc, seed, lr=args.lr)
            rows.extend(r)
            if sc == "gradual_trend" and seed == args.seeds[0] and "adaptive" in traces:
                figure(series, traces, figdir / "adaptive_gradual_trend.png",
                       f"gradual_trend, seed {seed}")
        print(f"done {sc}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "adaptive_sanity.csv", index=False)
    cols = ["scenario", "method", "clean_pre_alarm_rate", "clean_settled_alarm_rate", "fa_segments",
            "first_fa_after_onset", "recovery_after_onset", "recall_spike", "recall_contextual", "recall_burst",
            "recall_stuck", "poisoning_rate"]
    lines = [
        "# Phase 4 sanity check: adaptive vs baselines",
        "",
        f"seeds {args.seeds}, mean ± std. lr={args.lr or 'default'}. Metrics follow docs/evaluation_protocol.md.",
        "poisoning_rate = fraction of update uses (windows in SGD batches or threshold estimates) that overlap an anomaly.",
        "",
        aggregate(df)[cols].to_markdown(index=False),
        "",
        "## Adaptive-method internals (mean over seeds)",
        "",
    ]
    ad = df[df.method.isin(["naive_online", "adaptive", "thr_only"])].groupby(["scenario", "method"])[
        ["n_confirms", "n_confirm_before_onset", "n_confirm_after_onset", "first_confirm_delay",
         "n_resets", "n_updates", "step_p99_ms"]].mean().round(2)
    lines.append(ad.to_markdown())
    lines += ["",
              "Confirmations before onset (or on the control, which has no onset) are false regime changes. The "
              "control has slow stationary wander, which the monitor treats as benign drift. The report should "
              "count these as false confirmations and not as drift detections."]
    (out / "adaptive_sanity.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out / 'adaptive_sanity.md'}")


if __name__ == "__main__":
    main()
