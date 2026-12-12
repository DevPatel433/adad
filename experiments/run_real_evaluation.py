"""Run the arms and ablations on real datasets (NAB, SMAP/MSL, SMD). Run this on your own machine after
placing the data as the README describes. Real series have no drift ground truth, so recovery is not
computed. The primary outputs are poisoning, event recall and precision, detection delay, and FA rate.

  python experiments/run_real_evaluation.py --nab_dir data/nab --smap_dir data/smap_msl --smd_dir data/smd \
      --out results/real --max_series 0
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from adad.evaluation import ADAPTIVE_VARIANTS, prepare, run_adaptive, run_metrics, run_periodic, run_static
from adad.loaders import iter_series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nab_dir")
    ap.add_argument("--smap_dir")
    ap.add_argument("--smd_dir")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--max_series", type=int, default=0, help="0 = all series")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, series in enumerate(iter_series(args.nab_dir, args.smap_dir, args.smd_dir)):
        if args.max_series and i >= args.max_series:
            break
        t0 = time.time()
        prep = prepare(series)
        results = [run_static(series, prep), run_periodic(series, prep), run_periodic(series, prep, oracle=True)]
        results += [run_adaptive(series, prep, n, ov) for n, ov in ADAPTIVE_VARIANTS.items()]
        for res in results:
            m, _, _ = run_metrics(series, res)
            rows.append({"dataset": series.dataset, "series": series.name, "method": res.method, **m})
        print(f"{series.dataset}/{series.name}: {time.time() - t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(out / "runs_real.csv", index=False)  # checkpoint after each series
    print(f"wrote {len(rows)} rows to {out / 'runs_real.csv'}")


if __name__ == "__main__":
    main()
