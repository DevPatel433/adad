**Final results:** everything in results/ except results/tuning/ and results/evaluation_floor/. Those two folders hold rejected variants, kept for the record.

# adad: Adaptive Streaming Anomaly Detection

Phases 0 and 1: data loaders, windowing, static baselines, and evaluation metrics.

## Setup

    uv venv && source .venv/bin/activate
    uv pip install -e ".[dev]"

## Data layout (download manually, see report/data_notes.md)

    data/
      nab/        clone of numenta/NAB: data/**/*.csv and labels/combined_windows.json
      smap_msl/   Telemanom layout: train/, test/, labeled_anomalies.csv
      smd/        OmniAnomaly layout: train/, test/, test_label/

## Phase 0: explore

    python experiments/explore.py --nab_dir data/nab --smap_dir data/smap_msl --smd_dir data/smd --out report/figures

## Phase 1: baselines

    python experiments/run_baselines.py --nab_dir data/nab --smap_dir data/smap_msl --smd_dir data/smd --out results

Outputs: results/baselines_per_series.csv and results/baselines_summary.md.

## Tests

    pytest -q

## Phase 2: streaming pipeline

Runs with no data download (synthetic scenario), using the numpy PCA scorer:

    python experiments/run_stream.py --synthetic gradual_trend --scorer pca
    python experiments/run_stream.py --synthetic gradual_trend --scorer pca --speed 2000   # paced replay

On a dataset with torch installed, use the convolutional autoencoder:

    python experiments/run_stream.py --smd_dir data/smd --series machine-1-1 --scorer conv

Output: `results/stream/latency_report.md` and `latency.json`, with p50/p99 scoring latency, the
memory footprint, detection metrics, and a stream-vs-batch correctness check.

## Phase 3: controlled drift and anomalies

    python experiments/failure_static.py --seeds 5

Output: `report/figures/failure_gradual_trend.png`, `report/figures/failure_grid.png`, and
`results/failure/static_failure.md`. Scenarios: control, gradual_trend, seasonal_shift, abrupt_step.
Drift and anomaly labels are separate: `drift_phase` vs `anomaly_labels`. See `docs/build_log.md`.

## Test status

Run `pytest -q`. The torch smoke test is skipped when torch is not installed. The convolutional
autoencoder (`src/adad/models_torch.py`) has not been run yet and needs a torch environment.

## Phase 4: adaptive detector

    python experiments/run_adaptive_sanity.py --seeds 0 1 2 --out results/adaptive --figdir report/figures

Compares static, naive periodic retraining, naive online learning, the adaptive method, and a
threshold-only variant. Output: `results/adaptive/adaptive_sanity.md`, `.csv`, and
`report/figures/adaptive_gradual_trend.png`. Tuning used seeds 10 and 11. See `docs/tuning_log.md`.

The adaptive model is a tied linear autoencoder trained by numpy SGD with QR retraction
(`src/adad/linear_ae.py`). Torch is not required for Phase 4.

## Tests

    pytest -q        # or: python3 -m pytest -q

## Phase 5: evaluation (fresh seeds 100–109)

    python experiments/run_evaluation.py --out results/evaluation        # about 5 minutes
    python experiments/analyze_evaluation.py --out results/evaluation --figdir report/figures

Arms: static, periodic (unlabeled), periodic oracle, adaptive. Ablations: no gate, no drift detector, K ∈ {2, 8, 16}.
Output: tables in `results/evaluation/`, figures in `report/figures/eval_*.png`, and the write-up in
`docs/phase5_report.md`. The dense-anomaly failure is analyzed there.

## Fetching the real datasets (run on a machine with network access)

    TELEMANOM_ZIP_URL=<archive link from the Telemanom README> scripts/fetch_data.sh data

The script clones NAB and OmniAnomaly (for SMD), downloads the SMAP/MSL archive, and checks the layout.
The Telemanom link is not hardcoded. Copy it from that repo's README, because hosted links change.
Then run the Phase 1 baselines and the real-data evaluation shown above.
