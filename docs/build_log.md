# Build log: issues found while building Phases 2 and 3

These are for the technical report. Each one changed a result before it was fixed, and each is a
judgment call a reader would want to see.

## 1. Whole-segment false-alarm counting hid alarm storms
**Symptom.** A detector that alarmed on every settled point after a drift showed zero false-alarm
segments in the settled phase.
**Cause.** The storm ran continuously across the injected anomalies, so each alarm segment overlapped
a true event and was counted as a true alarm.
**Fix.** False alarms are alarm points outside true events, counted as segments
(`metrics.event_metrics`). Phase 1 event metrics used the old definition and are corrected.

## 2. Windows that overlap an anomaly were counted as false alarms
**Symptom.** Clean-point alarm rates on a drift-free control were 3 to 8% against an ideal of 1%.
**Cause.** A window scored at point t covers the 64 samples ending at t. An anomaly therefore
affects scores for 63 points after it ends. Those points carry no label, but the window contains
the anomaly.
**Fix.** `metrics.contaminated_mask` extends each anomaly forward by the window length. Alarms there
are not false alarms, and clean-point rates exclude them.

## 3. A random-walk baseline made the control non-stationary
**Symptom.** The control scenario (no drift) showed rising alarm rates after the train region.
**Cause.** An unbounded random walk changes the variance over time. The test-region std rose
relative to the train region.
**Fix.** The slow component is a mean-reverting AR(1) with phi = 0.999 and stationary std 0.02.
It still wanders over long time scales, but its variance stays bounded.

## 4. Calibration size limited threshold accuracy
**Symptom.** Control alarm rates varied from 0.1% to 16% across seeds.
**Cause.** A 0.99 quantile estimated from 1,200 heavily autocorrelated scores (overlapping windows)
is unstable. The effective sample size is far smaller than 1,200.
**Fix.** Phase 3 fits on the first half of the train region and calibrates on the second half,
which gives about 3,000 points. Phase 1 keeps its frozen 80/20 split. This is a documented
difference between phases, not a silent one.

## 5. The rolling z-score smooths out short spikes
**Observation, not a bug.** The static z-score averages max|z| over 64 steps. A 5-sigma single-point
spike contributes about 5/64 to the average, so the detector only sees it weakly. Spike recall for
this detector therefore reflects its smoothing choice, not drift. The report should say so.

## 6. What the static failure table shows
- Gradual trend: both detectors alarm once the level passes the threshold, about 150 samples after onset.
- Abrupt step: the z-score alarms on every settled point. PCA also alarms, because the residual is
  off-subspace after a level change.
- Seasonal shift (frequency change, same marginal distribution): the z-score misses it entirely,
  while PCA alarms on about half of settled points. Each detector fails in a different way.
- Contextual anomalies (normal values at the wrong time): the z-score detects about 10% to 50%
  depending on seed, because its score depends only on the marginal. PCA detects all of them, because
  reconstruction is sensitive to temporal shape.

The point for the report is that drift and anomaly are distinguished by different signals, and a
static detector can fail on drift that its marginal statistics barely register.


## Phase 4 issues (adaptive detector)

### 7. Threshold censoring
A threshold set as a quantile of accepted scores only sees scores below itself, so it ratchets down.
Control clean alarms rose to 7%. Fix: scores up to a guard (2x calibration threshold) enter the
estimate even when they are quarantined. Control clean alarms dropped to about 1%.

### 8. The KS test fires on a periodic score process
Reconstruction error depends on the sinusoid's phase. A recent window shorter than one period is not
phase-balanced, so KS distances are large with no drift present. Fix: the recent window spans one
period, KS uses every 2nd score, and confirmation needs 4 checks 50 samples apart.

### 9. Benign wander is a regime change at the monitor's time scale
The control's stationary wander has a memory of about 1000 samples and moves the local score level
by about 15%. The monitor confirms this as drift, and each run has about one false confirmation on the
control. The benchmark was not changed to hide this. It is reported in the internals table.

### 10. A confirmation reset absorbs anomalies
Resetting the threshold to all scores since the streak began pulled in spikes and bursts, and the
threshold jumped to about 3.5x the normal level. Fix: a robust filter drops scores more than 5 robust
sigmas above the median before the reset.

### 11. Reading the adaptive results honestly
The gated method cuts poisoning from about 7% (naive online or periodic learning) to about 2%. It
keeps settled false alarms near 1% after drift, where the static detector stays in an alarm storm.
It costs some sensitivity: spike recall after an abrupt step falls to about 0.67 (static: 1.0), and
recovery after an abrupt step takes about 280 samples. Naive learning tracks drift just as well,
because it also absorbs the anomalies. That is the trade-off the report should describe.
