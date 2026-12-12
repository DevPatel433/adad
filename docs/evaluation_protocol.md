# Evaluation protocol (Phase 1, frozen before any tuning)

## Splits
For each series:
- **fit** = first 80% of the train split. Used to fit the scaler and detector parameters.
- **calibration** = last 20% of the train split. Used only to set the alarm threshold.
- **test** = everything after `train_end`. Used once per configuration to report results.

NAB has no official split. The first 15% is treated as train (`nab_train_frac`).

## Assumptions to check per dataset
- Train splits are treated as anomaly-free. Labels are used only for the test split.
  `report/data_notes.md` records the count of labeled anomalies that fall inside the fit split
  for NAB, where this assumption can be violated.

## Threshold
threshold = 0.99 quantile of calibration scores, per detector, per series. The quantile is fixed
before looking at test results.

## Metrics
| Metric | Meaning |
|---|---|
| point_f1 | Pointwise F1 at the calibrated threshold |
| point_adjust_f1 | Reported, with the caveat that it inflates scores |
| event_recall | Fraction of anomaly events with at least one alarm |
| event_precision | Fraction of alarm segments overlapping a true event |
| mean_delay | Points from event onset to first alarm, averaged over detected events |
| fa_per_day | False-alarm segments per day (per 1k points if sampling rate unknown) |
| oracle_point_f1 | Best F1 with test-chosen threshold. Upper bound only |

## Window-aware evaluation (added in Phase 2)
A window scored at point t covers the `window` samples ending at t. An anomaly therefore affects
scores for `window - 1` points after it ends. `metrics.contaminated_mask` marks those points.
Alarms on them are expected behavior, not false alarms, and clean-point rates exclude them.
Phase 1 event metrics were recomputed under this definition. See `docs/build_log.md`.

## Phase 3 differences
- Fit on the first 50% of the train region and calibrate on the second 50%, which gives about 3,000
  calibration points. The 80/20 split in Phase 1 gave unstable thresholds on synthetic data
  (`docs/build_log.md`, item 4).
- Synthetic control alarm rates are a sanity check. The clean-pre rate should be near 1%
  (measured: about 1.3% for the z-score and 2.0% for PCA).

## Rules
1. No threshold or hyperparameter is chosen on test labels.
2. Every series is reported. No cherry-picking channels.
3. Seeds: baselines run with seed 0 in Phase 1. Multi-seed runs start in Phase 5.
4. Results tables state the window length, quantile, and split fractions.
