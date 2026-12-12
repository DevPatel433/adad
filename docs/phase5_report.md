# Phase 5: evaluation of the adaptive detector

## Setup
- **Seeds:** 100–109 (10 per configuration). These were not used for any tuning or design choice in Phase 4, and every parameter was frozen before the run.
- **Scenarios:** control (no drift), gradual trend, seasonal shift, abrupt step, and dense gradual (gradual trend with about six times the default anomaly density).
- **Arms:** static (PCA fit once, fixed threshold); periodic retrain (refit every 2000 samples on the last 4000 windows, no labels); periodic oracle (the same, trained only on anomaly-free windows, which is an upper bound and not deployable); adaptive (full method).
- **Ablations:** no gate (quarantine off), no drift detector (confirmation off), persistence K ∈ {2, 4, 8, 16}.
- **Statistics:** mean with 95% bootstrap CI over seeds (10,000 resamples); two-sided Wilcoxon signed-rank on seed-paired differences, Holm-corrected within each scenario and metric.
- **Conventions:** 1 sample = 1 minute (1440 per day) for false alarms per day, since synthetic data has no real duration. Poisoning = distinct anomalous windows that entered any training batch ÷ anomalous windows in the test region.

## Main results (means over 10 seeds; full CIs in `results/evaluation/main_arms.md`)

| scenario | method | event recall | steady clean FA rate | poisoning |
|---|---|---|---|---|
| control | static | 1.00 | 0.023 | 0.00 |
| control | periodic | 0.55 | 0.000 | 0.78 |
| control | adaptive | 0.98 | 0.004 | 0.08 |
| gradual trend | static | 1.00 | 1.000 | 0.00 |
| gradual trend | periodic | 0.50 | 0.000 | 0.78 |
| gradual trend | adaptive | 1.00 | 0.010 | 0.08 |
| seasonal shift | static | 1.00 | 0.544 | 0.00 |
| seasonal shift | adaptive | 0.99 | 0.006 | 0.08 |
| abrupt step | static | 1.00 | 1.000 | 0.00 |
| abrupt step | periodic | 0.43 | 0.000 | 0.78 |
| abrupt step | adaptive | 0.89 | 0.006 | 0.09 |
| dense gradual | static | 1.00 | 1.000 | 0.00 |
| dense gradual | periodic | 0.18 | 0.000 | 0.87 |
| dense gradual | adaptive | 0.51 | 0.000 | 0.25 |

**What the adaptive method achieves.** It keeps poisoning near 8% on the three ordinary scenarios, against 78% for unlabeled periodic retraining. It returns the steady clean alarm rate to about 1% after drift, where the static detector stays in an alarm storm. Recall stays at 0.89–1.00 on those scenarios. Recovery after an abrupt step takes about 550 samples on average, with no censored runs.

**What it does not achieve.** Under dense anomalies, poisoning rises to 25% and recall falls to 0.51. The periodic arm is worse on both. Those dense scenarios are an extreme case in which about 60% of test windows overlap an anomaly.

**Trade-offs.** Unlabeled periodic retraining has the lowest false-alarm rate, but only because its threshold has absorbed the anomalies, so it has almost stopped alarming. Its low false-alarm rate hides a loss of recall. The static detector has zero poisoning because it never updates, which makes the adaptive-minus-static poisoning comparison trivial. It should be read as "the adaptive method learns at all," not as a meaningful difference.

## Ablations: each component removed produces a specific failure

| ablation | what breaks | evidence (mean over seeds) |
|---|---|---|
| no gate (quarantine off) | Anomalies enter training | Poisoning 0.37 vs 0.08 (abrupt, gradual, seasonal); recall drops to 0.46 (abrupt), 0.21 (dense) |
| no drift detector | Quarantine is never released, so the model never adapts and the storm persists | Steady FA rate 1.00 (abrupt), 0.60 (gradual), 0.90 (dense); recovery censored in 10/10 abrupt runs |
| K = 2 | Confirms on short bursts and wander | More confirmations: about 2.9 per gradual run vs 1.8 at K=4; steady FA 0.032 on gradual |
| K = 16 | Slow to confirm | Recovery after an abrupt step 1064 samples vs 552 at K=4 |

K = 4 is a reasonable middle. The persistence sweep is in `results/evaluation/ablations.md` and `report/figures/eval_persistence_sweep.png`.

## Why the dense case fails
The gate works by holding high-score windows out of training until the drift monitor confirms a regime change. In the dense scenario, anomalies cover about 60% of windows. Their scores are elevated for long enough that the KS monitor confirms a "drift." At confirmation, the quarantined windows from that streak are released into training. I checked this directly on seeds 100–102:

| seed | confirmations | released windows | of which anomalous |
|---|---|---|---|
| 100 | 6449, 6999, 10199 (onset 8000) | 331 | 236 |
| 101 | 6749 | 131 | 131 |
| 102 | 6749, 7549, 7949 | 254 | 254 |

Almost every window released at confirmation is anomalous. The gate holds the anomalies back, and the confirmation step lets them through. Two of the three seeds also confirm before the drift onset. The breadth check does not catch this, because dense anomalies also cover all channels.

The fix is future work. The release step should keep only windows whose scores fall below the guard, or should require evidence that the elevated scores are a level shift rather than a sustained run of anomalies.

## Limitations
- **Synthetic data only.** Phase 5 does not use SMAP, MSL, SMD, or NAB. Those need downloads, which the sandbox cannot do.
- **Sampling rate is assumed.** False alarms per day assume 1 sample = 1 minute.
- **Small sample for tests.** With 10 seeds, the smallest exact two-sided Wilcoxon p-value is 0.002. Holm correction is applied within each scenario and metric.
- **Censored recovery.** Recovery is censored when the alarm rate never returns to baseline. The paired Wilcoxon test on recovery drops censored pairs, so it is biased and reported for context only.
- **Oracle arm.** Periodic-oracle uses labels, so it is an upper bound and not a method anyone can deploy.
- **Parameter history.** Phase 4 tuning used seeds 10 and 11, and some decisions were made after looking at seeds 0–2. Phase 5 uses fresh seeds 100–109, but the method's design was shaped by earlier looks at the synthetic data.

## Files
- `results/evaluation/runs.csv`: one row per run and metric.
- `results/evaluation/main_arms.md`, `ablations.md`, `statistics.md`: tables with CIs and tests.
- `report/figures/eval_fa_over_time.png`: clean false-alarm rate over time, by arm and scenario.
- `report/figures/eval_poisoning_over_time.png`: cumulative poisoning over time.
- `report/figures/eval_ablation.png`: ablation bars with CIs.
- `report/figures/eval_persistence_sweep.png`: K sweep.

## Follow-up: attempts to fix the dense-anomaly leak (after this report was written)

Tuning seeds 200–202 were used for all of these. Evaluation seeds 100–109 were not reused. The fixed
guard, the original release step, and the original reset remain the defaults, so the numbers above
still reproduce.

| candidate | result on tuning seeds |
|---|---|
| release filter (keep only released windows within k robust sigmas of the streak) | no change to dense poisoning (0.284 → 0.284) |
| strict reservoir (replay only windows scored below the calibration threshold) | dense poisoning 0.251; no gain |
| cap threshold reset at the fixed guard | dense poisoning 0.067 but steady FA 0.67; breaks drift recovery |
| regime-relative guard, k = 3 to 30 | poisoning worse than the fixed guard at every k |

Where anomalous windows enter training (dense, seeds 200–201): about 3,600 uses come from the
accepted and replay path, and about 100–250 from the release step. The confirmation itself is the
main route. Dense anomaly stretches look like a sustained level shift to the KS test, so the monitor
confirms and rebases on anomalous scores.

## Real-data evaluation: status
Real datasets (NAB, SMAP/MSL, SMD) have not been run. The sandbox cannot reach GitHub or PyPI. The
runner `experiments/run_real_evaluation.py` and the baseline runner `experiments/run_baselines.py` are
ready. They were smoke-tested on a fake NAB-format series, which checks the code path only and says
nothing about performance.

## Follow-up: confirmation floor (fresh seeds 300–309)

A confirmation floor (`confirm_floor=0.10`) requires the 10th percentile of recent scores to clear the
reference's 90th percentile before a regime change is confirmed. On fresh seeds it significantly reduces
poisoning on control, gradual trend, seasonal shift, and abrupt step (reductions of 0.025–0.042,
p ≤ 0.01). It removes confirmations before drift onset. It leaves the dense-anomaly leak largely in
place (poisoning 0.25 → 0.22, p = 0.43), and it costs about 50 samples of recovery on the abrupt step
(p = 0.01). Full per-scenario tables: `results/confirm_check/summary_floor_q10.md`. The flag is off by
default, so the Phase 5 numbers above still reproduce.

## Full re-run with the confirmation floor on (seeds 100–109)

The floor-on grid is in `results/evaluation_floor/` (figures in `report/figures_floor/`). It is not
the default. Per-seed results show that the floor can stop confirmation altogether, which leaves an
alarm storm that never ends. Two runs hit that: gradual seed 109 (steady FA rate 1.00) and dense seed
102 (steady FA rate 1.00, recovery never reached). Mean adaptive steady FA rises from 0.010 to 0.106
on gradual trend. Dense poisoning stays near 0.20–0.25. The fresh-seed check on 300–309 missed these
runs. The floor stays off.

The dense-anomaly leak is still open. A forced rebase after a sustained alarm storm is the next
safeguard to test, and it would also guard the baseline against the storm failure.
