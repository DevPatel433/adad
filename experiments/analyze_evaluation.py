"""Phase 5 analysis: bootstrap CIs over seeds, paired Wilcoxon tests with Holm correction, tables, figures.

  python experiments/analyze_evaluation.py --runs results/evaluation/runs.csv --curves results/evaluation \
      --out results/evaluation --figdir report/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adad.evaluation import ADAPTIVE_VARIANTS, boot_ci, holm, paired_wilcoxon

SCEN = ["control", "gradual_trend", "seasonal_shift", "abrupt_step", "dense_gradual"]
DRIFT = ["gradual_trend", "seasonal_shift", "abrupt_step", "dense_gradual"]
ARMS = ["static", "periodic", "periodic_oracle", "adaptive"]
ABL = ["no_gate", "no_drift", "K2", "K8", "K16"]
COMPARE = ["static", "periodic", "periodic_oracle"] + ABL
METRICS = ["event_recall", "event_precision", "mean_delay_windows", "fa_per_day",
           "steady_fa_rate", "recovery_windows", "poisoning_rate"]
TEST_METRICS = ["poisoning_rate", "steady_fa_rate", "event_recall", "fa_per_day", "mean_delay_windows"]


def fmt(v):
    m, lo, hi = v
    if np.isnan(m):
        return "n/a"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def cell(df, scen, method, metric):
    sub = df[(df.scenario == scen) & (df.method == method)][metric].values.astype(float)
    if metric == "recovery_windows":
        rec = sub[~np.isnan(sub)]
        if np.isnan(sub).all() and not (sub == 0).any():
            pass
        censored = int(np.isnan(sub).sum())
        if rec.size == 0:
            return f"all censored ({censored}/{sub.size})"
        return fmt(boot_ci(rec)) + f"; censored {censored}/{sub.size}"
    return fmt(boot_ci(sub))


def arm_table(df, arms, scens, metrics):
    rows = []
    for scen in scens:
        for m in arms:
            if not ((df.scenario == scen) & (df.method == m)).any():
                continue
            r = {"scenario": scen, "method": m}
            for metric in metrics:
                r[metric] = cell(df, scen, m, metric)
            rows.append(r)
    return pd.DataFrame(rows)


def wilcoxon_table(df):
    rows = []
    for scen in SCEN:
        mets = TEST_METRICS + (["recovery_windows"] if scen in DRIFT else [])
        for metric in mets:
            piv = df[df.scenario == scen].pivot(index="seed", columns="method", values=metric)
            pvals, cmp_rows = [], []
            for other in COMPARE:
                if other not in piv or "adaptive" not in piv:
                    continue
                p, n, d = paired_wilcoxon(piv["adaptive"].values, piv[other].values)
                pvals.append(p)
                cmp_rows.append((scen, metric, other, n, d, p))
            adj = holm(pvals)
            for (s, mt, other, n, d, p), pa in zip(cmp_rows, adj):
                rows.append({"scenario": s, "metric": mt, "adaptive_vs": other, "n_pairs": n,
                             "mean_diff_adaptive_minus_other": round(d, 4), "p_raw": p, "p_holm": pa})
    return pd.DataFrame(rows)


def k_sweep(df, scens):
    rows = []
    for scen in scens:
        for k in ["K2", "adaptive", "K8", "K16"]:
            name = "K4 (adaptive)" if k == "adaptive" else k
            sub = df[(df.scenario == scen) & (df.method == k)]
            if sub.empty:
                continue
            rec = sub.recovery_windows.values
            rows.append({"scenario": scen, "K": name,
                         "poisoning": fmt(boot_ci(sub.poisoning_rate.values)),
                         "steady_fa": fmt(boot_ci(sub.steady_fa_rate.values)),
                         "event_recall": fmt(boot_ci(sub.event_recall.values)),
                         "mean_delay_windows": fmt(boot_ci(sub.mean_delay_windows.values)),
                         "recovery": (fmt(boot_ci(rec[~np.isnan(rec)])) if (~np.isnan(rec)).any() else "all censored")
                         + f"; censored {int(np.isnan(rec).sum())}/{rec.size}",
                         "confirms_before_onset": fmt(boot_ci(sub.n_confirm_before_onset.values))})
    return pd.DataFrame(rows)


def load_curves(curve_dir, scen):
    return np.load(Path(curve_dir) / f"curves_{scen}.npz")


def fig_fa_over_time(curve_dir, figdir):
    methods = ["static", "periodic", "periodic_oracle", "adaptive"]
    fig, axes = plt.subplots(len(SCEN), 1, figsize=(12, 2.4 * len(SCEN)), sharex=True)
    for ax, scen in zip(axes, SCEN):
        z = load_curves(curve_dir, scen)
        for m in methods:
            stack = np.stack([z[f"{m}__{s}__fa"] for s in SEEDS])
            t = np.arange(stack.shape[1])[::25]
            sub = stack[:, ::25]
            mid = np.nanmedian(sub, axis=0)
            lo, hi = np.nanpercentile(sub, 10, axis=0), np.nanpercentile(sub, 90, axis=0)
            ax.plot(t, mid, lw=1.1, label=m)
            ax.fill_between(t, lo, hi, alpha=0.12)
        ax.axvline(6000, color="k", lw=0.6, ls=":")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("clean FA rate", fontsize=8)
        ax.set_title(scen, fontsize=9, loc="left")
    axes[0].legend(fontsize=7, ncol=4, loc="upper left")
    axes[-1].set_xlabel("sample index (dotted = train/test split). Line: median over 10 seeds, band: 10th-90th percentile")
    fig.tight_layout()
    fig.savefig(figdir / "eval_fa_over_time.png", dpi=110)
    plt.close(fig)


def fig_poisoning_over_time(curve_dir, figdir):
    methods = ["periodic", "no_gate", "adaptive", "no_drift", "K2"]
    scens = ["gradual_trend", "dense_gradual"]
    fig, axes = plt.subplots(len(scens), 1, figsize=(12, 2.8 * len(scens)), sharex=True)
    for ax, scen in zip(axes, scens):
        z = load_curves(curve_dir, scen)
        for m in methods:
            stack = np.stack([z[f"{m}__{s}__cum"] for s in SEEDS])
            t = np.arange(stack.shape[1])[::25]
            sub = stack[:, ::25]
            ax.plot(t, np.median(sub, axis=0), lw=1.2, label=m)
            ax.fill_between(t, np.percentile(sub, 10, axis=0), np.percentile(sub, 90, axis=0), alpha=0.12)
        ax.set_ylabel("cumulative poisoning", fontsize=8)
        ax.set_title(scen, fontsize=9, loc="left")
        ax.axvline(8000, color="k", lw=0.6, ls=":")
    axes[0].legend(fontsize=7, ncol=5, loc="upper left")
    axes[-1].set_xlabel("sample index (dotted = drift onset). Fraction of anomalous windows absorbed into training so far")
    fig.tight_layout()
    fig.savefig(figdir / "eval_poisoning_over_time.png", dpi=110)
    plt.close(fig)


def fig_ablation(df, figdir):
    variants = ["adaptive", "no_gate", "no_drift", "K2", "K16"]
    metrics = [("poisoning_rate", "poisoning (absorbed anomalous windows)"),
               ("steady_fa_rate", "steady clean FA rate"),
               ("event_recall", "event recall")]
    fig, axes = plt.subplots(2, len(metrics), figsize=(13, 6.5))
    for row, scen in enumerate(["gradual_trend", "abrupt_step"]):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            means, lo, hi = [], [], []
            for v in variants:
                mu, l, h = boot_ci(df[(df.scenario == scen) & (df.method == v)][metric].values)
                means.append(mu); lo.append(mu - l); hi.append(h - mu)
            ax.bar(range(len(variants)), means, yerr=[lo, hi], capsize=3, color="0.6")
            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels(variants, rotation=30, fontsize=8)
            ax.set_title(f"{scen}: {label}", fontsize=8, loc="left")
    fig.suptitle("Ablations. Bars: mean over 10 seeds, error bars: 95% bootstrap CI", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "eval_ablation.png", dpi=110)
    plt.close(fig)


def fig_k_sweep(df, figdir):
    ks = [2, 4, 8, 16]
    names = ["K2", "adaptive", "K8", "K16"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    panels = [("poisoning_rate", "poisoning"), ("steady_fa_rate", "steady clean FA rate"),
              ("event_recall", "event recall"), ("mean_delay_windows", "mean detection delay (samples)")]
    for ax, (metric, label) in zip(axes, panels):
        for scen in ["gradual_trend", "dense_gradual", "control"]:
            mu, lo, hi = [], [], []
            for n in names:
                m, l, h = boot_ci(df[(df.scenario == scen) & (df.method == n)][metric].values)
                mu.append(m); lo.append(l); hi.append(h)
            ax.errorbar(ks, mu, yerr=[np.array(mu) - lo, np.array(hi) - np.array(mu)], marker="o", capsize=3,
                        label=scen, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels(["2", "4", "8", "16"])
        ax.set_xlabel("persistence K (checks)")
        ax.set_title(label, fontsize=9, loc="left")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "eval_persistence_sweep.png", dpi=110)
    plt.close(fig)


def write_md(path, title, intro, tables):
    lines = [f"# {title}", "", intro, ""]
    for head, table in tables:
        lines += [f"## {head}", "", table.to_markdown(index=False), ""]
    Path(path).write_text("\n".join(lines))


SEEDS = list(range(100, 110))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/evaluation/runs.csv")
    ap.add_argument("--curves", default="results/evaluation")
    ap.add_argument("--out", default="results/evaluation")
    ap.add_argument("--figdir", default="report/figures")
    args = ap.parse_args()
    out, figdir = Path(args.out), Path(args.figdir)
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.runs)

    arms = arm_table(df, ARMS, SCEN, METRICS)
    abl = arm_table(df, ["adaptive"] + ABL, SCEN, ["poisoning_rate", "steady_fa_rate", "event_recall",
                                                    "mean_delay_windows", "recovery_windows", "n_confirm_before_onset"])
    wil = wilcoxon_table(df)
    ksw = k_sweep(df, ["gradual_trend", "abrupt_step", "dense_gradual", "control"])

    intro_common = ("10 seeds (100-109), fresh and unused for design. Values: mean [95% bootstrap CI over seeds]. "
                    "Conventions: poisoning = fraction of anomalous windows that entered training; "
                    "fa_per_day assumes 1 sample = 1 minute; recovery in samples after drift onset, censored when the "
                    "alarm rate never returned to baseline. See src/adad/evaluation.py.")
    write_md(out / "main_arms.md", "Phase 5: main arms", intro_common, [("Arms", arms)])
    write_md(out / "ablations.md", "Phase 5: ablations",
             intro_common + " no_gate removes the quarantine, no_drift removes the drift confirmation, "
             "K* sets the persistence length.", [("Ablations", abl), ("Persistence sweep", ksw)])
    stats_intro = ("Two-sided Wilcoxon signed-rank tests on seed-paired values (adaptive minus comparator). "
                   "Holm correction applied within each scenario and metric across the 8 comparators. "
                   "Recovery pairs with a censored value are dropped, so that comparison is biased and reported for context only.")
    write_md(out / "statistics.md", "Phase 5: paired statistics", stats_intro, [("Wilcoxon", wil)])

    fig_fa_over_time(args.curves, figdir)
    fig_poisoning_over_time(args.curves, figdir)
    fig_ablation(df, figdir)
    fig_k_sweep(df, figdir)
    print(f"wrote tables to {out} and figures to {figdir}")


if __name__ == "__main__":
    main()
