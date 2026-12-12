"""Phase 5 runner: every arm and ablation on every scenario and seed.

Fresh seeds (100-109) are used here. They were not used for tuning or design decisions.

  python experiments/run_evaluation.py --out results/evaluation
  python experiments/run_evaluation.py --scenarios gradual_trend --seeds 100 101 --out /tmp/smoke

Writes results/evaluation/runs.csv (one row per run) and curves_<scenario>.npz (rolling clean false-alarm
rate and cumulative poisoning per run, used by the figures).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adad.evaluation import (ADAPTIVE_VARIANTS, SCENARIOS_P5, prepare, run_adaptive, run_metrics,
                             run_periodic, run_static, scenario_series)

SEEDS = list(range(100, 110))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS_P5)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--out", default="results/evaluation")
    ap.add_argument("--confirm_floor", type=float, default=None,
                    help="apply a confirmation floor to every adaptive variant (see docs/tuning_log.md)")
    args = ap.parse_args()
    variants = {n: ({**ov, "confirm_floor": args.confirm_floor} if args.confirm_floor is not None else ov)
                for n, ov in ADAPTIVE_VARIANTS.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for scen in args.scenarios:
        curves = {}
        for seed in args.seeds:
            t0 = time.time()
            series = scenario_series(scen, seed)
            prep = prepare(series)
            results = [run_static(series, prep),
                       run_periodic(series, prep, oracle=False),
                       run_periodic(series, prep, oracle=True)]
            results += [run_adaptive(series, prep, name, ov) for name, ov in variants.items()]
            for res in results:
                m, fa_roll, cum = run_metrics(series, res)
                rows.append({"scenario": scen, "seed": seed, "method": res.method, **m})
                curves[f"{res.method}__{seed}__fa"] = fa_roll
                curves[f"{res.method}__{seed}__cum"] = cum
            print(f"{scen} seed {seed}: {time.time() - t0:.1f}s", flush=True)
        np.savez_compressed(out / f"curves_{scen}.npz", **curves)

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    print(f"wrote {len(df)} runs to {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
