"""Fresh-seed check for a candidate change: baseline adaptive vs a variant, paired by seed.

Use seeds that were not used for tuning. The default is 300-309 for the confirmation floor (q = 0.10).

  python experiments/run_confirm_check.py --variant floor_q10 --out results/confirm_check
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adad.evaluation import SCENARIOS_P5, boot_ci, paired_wilcoxon, prepare, run_adaptive, run_metrics, scenario_series

VARIANTS = {"baseline": {}, "floor_q10": dict(confirm_floor=0.10), "floor_q25": dict(confirm_floor=0.25)}
METRICS = ["poisoning_rate", "steady_fa_rate", "event_recall", "recovery_windows", "n_confirm_before_onset"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="floor_q10", choices=[v for v in VARIANTS if v != "baseline"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(300, 310)))
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS_P5)
    ap.add_argument("--out", default="results/confirm_check")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for scen in args.scenarios:
        for seed in args.seeds:
            s = scenario_series(scen, seed)
            prep = prepare(s)
            for name, ov in [("baseline", {}), (args.variant, VARIANTS[args.variant])]:
                m, _, _ = run_metrics(s, run_adaptive(s, prep, name, ov))
                rows.append(dict(scenario=scen, seed=seed, variant=name, **{k: m[k] for k in METRICS}))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"runs_{args.variant}.csv", index=False)

    lines = [f"# Fresh-seed check: baseline vs {args.variant}", "",
             f"Seeds {args.seeds[0]}–{args.seeds[-1]} ({len(args.seeds)} per scenario). Mean [95% bootstrap CI]. "
             "p = two-sided paired Wilcoxon, variant minus baseline.", ""]
    for scen in args.scenarios:
        lines += [f"## {scen}", "", "| metric | baseline | " + args.variant + " | mean diff | p |", "|---|---|---|---|---|"]
        for metric in METRICS:
            a = df[(df.scenario == scen) & (df.variant == "baseline")].sort_values("seed")[metric].values
            b = df[(df.scenario == scen) & (df.variant == args.variant)].sort_values("seed")[metric].values
            fa, fb = boot_ci(a), boot_ci(b)
            p, n, d = paired_wilcoxon(b, a)
            fmt = lambda t: "n/a" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
            lines.append(f"| {metric} | {fmt(fa)} | {fmt(fb)} | {d:+.3f} | {p:.3f} |" if n else f"| {metric} | {fmt(fa)} | {fmt(fb)} | n/a | n/a |")
        lines.append("")
    (out / f"summary_{args.variant}.md").write_text("\n".join(lines))
    print(f"wrote {out / f'summary_{args.variant}.md'}")


if __name__ == "__main__":
    main()
