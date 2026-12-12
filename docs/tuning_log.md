# Phase 4 tuning log

Tuning used seeds 10 and 11 only. The reporting seeds are 0, 1, and 2.

## Learning-rate sweep (after the uncensored threshold guard, before the robust reset)
Scenarios: control and gradual_trend, seeds 10 and 11, mean values.

| lr | control FA (clean_pre) | control contextual recall | control stuck recall | gradual settled clean alarm | poisoning |
|---|---|---|---|---|---|
| 0.5 | 0.010 | 1.00 | 1.0 | 0.138 | 0.016 (control) / 0.041 (gradual) |
| 0.1 | 0.010 | 1.00 | 1.0 | 0.007 | 0.015 (control) / 0.016 (gradual) |
| 0.02 | 0.012 | 0.75 | 0.5 | 0.003 | 0.022 (control) / 0.016 (gradual) |

lr = 0.1 was chosen. It keeps contextual and stuck-sensor recall at 1.0 and gives the lowest
settled alarm rate on the gradual trend among the settings that keep recall.

## Fixes made during tuning (each one changed a number, so they are recorded here)
1. Threshold censoring. The adaptive threshold was a quantile of accepted scores only, and accepted
   means below the threshold. That censored the estimate, so the threshold ratcheted down and
   control clean alarms rose to 7%. Scores between the threshold and a guard (2x the calibration
   threshold) now enter the estimate, which brought control clean alarms to about 1%.
2. Periodic score process. The reconstruction error depends on the sinusoid's phase. A 100-sample
   recent window covered half a cycle, so the KS test kept firing. The recent window now spans a
   full period (200 samples), the KS test uses every 2nd score to reduce autocorrelation, and the
   persistence gate is 4 checks spaced 50 samples apart.
3. Slow wander. The control's stationary wander has a memory of about 1000 samples, so its local
   score level moves about 15% over a few hundred samples. The drift monitor treats that as a
   benign regime change. It is counted as a false confirmation, not hidden by changing the benchmark.
4. Robust threshold reset. After a confirmed drift, the threshold was reset to all scores since
   the streak began, which absorbed the spikes and bursts inside that window. The reset now drops
   scores more than 5 robust sigmas above the median.

## Honest held-out note
Fix 4 was motivated by looking at the figure for gradual_trend, seed 0, which is a reporting seed.
The reporting seeds were looked at more than once, so they are not a clean held-out test. Phase 5
should use fresh seeds, and the scenario and the parameter choices should be frozen before it runs.

## Post-Phase-5 attempt: fixing dense-anomaly absorption (tuning seeds 200–202)

The goal was to cut dense-scenario poisoning (0.28) without breaking drift recovery. Evaluation seeds
100–109 were not used. Flags are off by default, so Phase 5 results still reproduce.

Where anomalous windows enter training (dense, seeds 200–201): about 3,600 uses come from the
accepted and replay path, and about 100–250 from the release step at confirmation. The release
filter (`release_mad_k`) therefore barely moves poisoning (0.284 → 0.284) and is not the main leak.

| variant | dense poisoning | dense steady FA | dense recall | gradual steady FA | gradual recovery |
|---|---|---|---|---|---|
| baseline | 0.284 | 0.000 | 0.430 | 0.012 | 3316 |
| strict_reservoir (replay only scores ≤ calibration threshold) | 0.251 | 0.000 | 0.413 | 0.013 | 1789 |
| cap_reset_at_guard (reset values clipped at 2× calibration threshold) | 0.067 | 0.667 | 0.908 | 0.008 | 3705 |
| both | 0.073 | 0.468 | 0.896 | 0.014 | 2246 |

Conclusion: no candidate fixes absorption without breaking recovery. Capping at a fixed guard blocks
the threshold from following real drift, because gradual-trend scores legitimately exceed 2× the
calibration threshold. The next candidate needs a regime-relative guard (for example, streak median
plus k robust sigmas, updated as the regime moves), tested on seeds 200–202 and then checked on fresh
seeds 300–309. Do not reuse seeds 100–109 for that check.

## Regime-relative guard (tuning seeds 200–202)

Guard = reference median + k robust sigmas, where the reference is the drift monitor's reference (set at
calibration and rebased on each confirmation). Tested against the fixed guard (2× calibration threshold).
Means over 3 seeds.

| variant | dense poisoning | dense recall | gradual poisoning | gradual steady FA | abrupt poisoning | abrupt recall |
|---|---|---|---|---|---|---|
| fixed guard (current) | 0.284 | 0.430 | 0.049 | 0.012 | ~0.09 | 0.875 |
| regime k=3 | 0.350 | 0.215 | 0.142 | 0.005 | ~0.18 | 0.750 |
| regime k=5 | 0.351 | 0.209 | 0.152 | 0.006 | ~0.19 | 0.583 |
| regime k=8 | 0.353 | 0.204 | 0.164 | 0.002 | ~0.21 | 0.625 |
| regime k=15 | 0.355 | 0.204 | 0.222 | 0.000 | 0.232 | 0.500 |
| regime k=30 | 0.355 | 0.204 | 0.226 | 0.000 | 0.238 | 0.542 |

Every regime-guard variant raises poisoning relative to the fixed guard. Narrow guards also cut
recall. Wide guards (k = 15, 30) give nearly identical results, so the guard is not the binding
constraint on dense absorption. Under the protocol, no candidate beat the baseline on tuning seeds,
so the fresh-seed check (300–309) was not run for this guard. The fixed guard stays the default.

Overall conclusion of the dense-absorption work: the guard, the reservoir, the threshold reset, and
the release filter each change where anomalies land, but none removes the leak. The dominant route
is the confirmation itself, since dense anomaly stretches look like a sustained regime change to the
KS test. The next candidate should change the confirmation test, not the guard.

## Confirmation floor (tuning seeds 200–202, then fresh seeds 300–309)

Change: confirmation also requires the 10th percentile of recent scores to lie above the reference's
90th percentile (`confirm_floor=0.10`). A real level shift lifts the whole distribution. An
anomaly-dense streak leaves many windows near normal.

Tuning (3 seeds): poisoning fell on gradual 0.049 → 0.037, abrupt 0.075 → 0.057, dense 0.284 → 0.253.
Pre-onset confirmations fell to zero. q = 0.25 cut dense poisoning to 0.19 but left a dense steady
false-alarm rate of 0.33, so it was not promoted.

Fresh check (seeds 300–309, paired Wilcoxon, variant minus baseline):

| scenario | poisoning diff (p) | steady FA diff (p) | recall diff | recovery diff (p) | pre-onset confirms |
|---|---|---|---|---|---|
| control | −0.042 (0.002) | 0.000 (0.98) | +0.025 | n/a | 1.1 → 0.0 |
| gradual trend | −0.025 (0.010) | +0.012 (0.24) | 0 | +1534 (0.19) | 0.9 → 0.0 |
| seasonal shift | −0.036 (0.002) | 0.000 (0.58) | +0.013 | −867 (0.25) | 0.9 → 0.0 |
| abrupt step | −0.030 (0.004) | +0.002 (0.23) | 0 | +53 (0.010) | 0.9 → 0.0 |
| dense gradual | −0.031 (0.43) | 0.000 | +0.104 | −449 (0.69) | 1.3 → 0.2 |

Verdict: a partial fix. It reduces poisoning significantly on four of five scenarios and removes the
benign early confirmations. It does not close the dense-anomaly leak (dense poisoning stays at 0.22).
It costs about 50 extra samples of recovery on the abrupt step (p = 0.01), and it may raise the
gradual-trend steady false-alarm rate (not significant; CI up to 0.05). The flag stays off by default
so the Phase 5 results still reproduce. Adopt it only after re-running Phase 5 with the flag on.

## Full Phase 5 re-run with the confirmation floor (seeds 100–109)

The flag-on run is in `results/evaluation_floor/` with figures in `report/figures_floor/`.
The baseline stays in `results/evaluation/`.

The floor fails catastrophically on some seeds. Per-seed adaptive steady FA rate:
- gradual trend, seed 109: 1.00 with the floor, 0.02 at baseline
- dense, seed 102: 1.00 with the floor (recovery never reached), 0.00 at baseline

The mechanism: if the low tail of recent scores never clears the reference's 90th percentile, the
monitor never confirms. Quarantine is never released and the threshold never rebases, so the alarm
storm never ends. The 300–309 check looked fine because it was a smaller sample and missed these runs.

Mean adaptive steady FA rate rises from 0.010 to 0.106 on gradual and from 0.000 to 0.100 on dense.
Poisoning changes are small, and dense poisoning stays near 0.20–0.25. The floor is not safe as a
default. It stays off.

Next safeguard to test: a forced rebase after a sustained alarm storm (a timeout on the storm, not
a change to the confirmation test), which would also guard the baseline against this failure mode.
