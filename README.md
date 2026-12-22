# 🕵️ Fraud Detection with Cost-Based Thresholds

Card fraud detection with temporal validation, cost-based thresholds, calibration and per-transaction explanations.

[![ci](https://github.com/MAJIIDMN/fraud-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/fraud-anomaly-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Reproduce](#reproduce) · [Data](#data) · [Limitations](#limitations) · [Roadmap](#roadmap)

Eight models on the newest 25% of the ULB credit card data (71,202 transactions, 94 frauds), trained on the oldest 60% and calibrated on the 15% in between. From `make eval` and `make results`:

| Model | PR-AUC (95% interval) | Recall @ 1% FPR | Precision@10 per hour | Total cost |
|---|---|---|---|---|
| Logistic regression, class weights | 0.782 (0.700 to 0.856) | 0.862 | 0.620 | 3081 |
| Isolation Forest (no labels) | 0.033 (0.025 to 0.045) | 0.447 | 0.010 | 10528 |
| Autoencoder (no labels) | 0.029 (0.022 to 0.043) | 0.309 | 0.000 | 10528 |
| LightGBM | TBD, not run (the `lightgbm` extra is not installed on the 836 MiB build machine; `configs/ulb-lightgbm.yaml` is ready) | TBD, not run | TBD, not run | TBD, not run |
| HistGradientBoosting, class weights | 0.775 (0.693 to 0.845) | 0.851 | 0.630 | 3007 |
| HistGradientBoosting + SMOTE | 0.795 (0.708 to 0.862) | 0.872 | 0.630 | 3292 |
| HistGradientBoosting + context window features | 0.744 (0.663 to 0.829) | 0.840 | 0.620 | 3327 |

Total cost uses the threshold chosen on the calibration slice, with a missed fraud costing 112 (the mean fraud amount on the training slice) and every review costing 5.

## Why

Fraud models are easy to make look good. Shuffle the rows before splitting and aggregate features see the future. Report accuracy on 0.17% fraud and a model that flags nothing scores 99.8%. Keep the 0.5 threshold and the decision ignores what a missed fraud costs. This project does the parts that make the numbers mean something:

- The split follows time: every model trains on the first 33 hours and is tested on the last 9.
- PR-AUC is the headline metric, with a bootstrap 95% interval, next to recall at a 1% false-positive rate and precision for a review team that checks 10 transactions an hour.
- The threshold minimises total cost on the calibration slice, and the report shows its cost next to the 0.5 cut on the test slice, even when 0.5 wins.
- Probabilities are calibrated (Platt) and checked with Brier, ECE and a reliability diagram.
- Every flagged transaction comes with Shapley values that tell an investigator which inputs pushed its score up.
- Supervised models are compared with two detectors that never see labels.

It is built on [tabkit](https://github.com/MAJIIDMN/tabkit) v0.1.2, a tabular ML kit installed as a tagged dependency. This repository holds only the fraud-specific stages, configs and scripts.

## Results

All numbers come from runs on a 2 vCPU VPS with 836 MiB RAM. Wall times: `make eval` 212 s, `make bench` 139 s, peak memory under 400 MB per run.

### What the model table shows

- ROC-AUC calls the unsupervised detectors good (0.934 and 0.941) while their PR-AUC is 0.03. With 94 frauds among 71,202 rows, ROC-AUC hides how many flagged rows are real.
- The supervised models sit within each other's intervals. The 95% interval of the best PR-AUC (SMOTE, 0.708 to 0.862) contains the point estimate of every other supervised model except unweighted boosting. On 94 test frauds, a gap of two points is noise.
- Boosting without any imbalance handling collapsed to PR-AUC 0.109 (raw log loss 0.170 against 0.003 with class weights). Class weights, undersampling and SMOTE all fix it, to within each other's intervals (0.775, 0.765 and 0.795).
- The context window features did not help on ULB (0.744 against 0.775). The PCA components already carry the signal, and global traffic counts say little about one card.

### Rolling-origin bench

A single holdout can flatter one model. `make bench` scores six candidates on three forward-moving test windows (each 10% of the rows):

| Rank | Candidate | PR-AUC, mean ± sd over 3 folds | ROC-AUC | Recall @ 1% FPR | Cost |
|---|---|---|---|---|---|
| 1 | HGB + SMOTE | 0.8048 ± 0.0555 | 0.9692 ± 0.0301 | 0.8613 ± 0.0375 | 1032 ± 387 |
| 2 | Logistic regression | 0.7827 ± 0.0846 | 0.9775 ± 0.0104 | 0.8461 ± 0.0637 | 1228 ± 491 |
| 3 | HGB, class weights | 0.7821 ± 0.0726 | 0.9691 ± 0.0215 | 0.8449 ± 0.0251 | 1148 ± 542 |
| 4 | HGB, undersampling | 0.7722 ± 0.0779 | 0.9780 ± 0.0160 | 0.8574 ± 0.0444 | 1159 ± 366 |
| 5 | Isolation Forest | 0.0349 ± 0.0171 | 0.9325 ± 0.0161 | 0.4035 ± 0.0454 | 4243 ± 1497 |
| 6 | Autoencoder | 0.0262 ± 0.0221 | 0.9064 ± 0.0603 | 0.2709 ± 0.1462 | 4544 ± 1215 |

The order matches the holdout: SMOTE first, then a tie between the logistic baseline and boosting. The fold-to-fold spread (± 0.06 to 0.08) is as large as the gaps between the top four. The last fold's test window overlaps the holdout test slice, so the bench is a second view, not an independent selection.

### Threshold

For the main model, HistGradientBoosting with class weights (chosen before the runs as the boosting baseline, not picked on the test slice):

| Threshold | Flagged | Caught fraud | Missed fraud | False alarms | Total cost |
|---|---|---|---|---|---|
| 0.5 on raw scores (default) | 96 | 70 | 24 | 26 | 3168 |
| Cost-optimal: 0.0271 on calibrated scores, chosen on the calibration slice | 131 | 73 | 21 | 58 | 3007 |

The cost-optimal threshold flags 35 more transactions, catches 3 more frauds and lowers the total cost by 5.1%. The effect depends on the model. For the class-weighted logistic regression, whose raw scores are inflated, 0.5 flags 1,976 transactions and costs 11,112; the cost threshold costs 3,081 (-72.3%). For SMOTE and the context-feature model the threshold chosen on the calibration slice did worse than 0.5 (3,292 against 3,006, and 3,327 against 3,004). That slice holds only 38 frauds, and the fraud rate changes between it and the test hours (0.089% against 0.132%).

### Calibration

<img src="docs/images/reliability.png" alt="Reliability diagram for ulb-hgb: raw and Platt-calibrated scores against the observed fraud rate per bin; the middle bins hold only a few transactions each" width="420">

Platt scaling lowered the Brier score of every model: boosting with class weights from 0.0006 to 0.0004, the logistic baseline from 0.0239 to 0.0005, and the Isolation Forest from 0.1703 to 0.0013. The reliability curve above looks jagged because 71,113 of the 71,202 test transactions fall in the lowest bin; the bins between 0.1 and 0.9 hold 1 to 14 transactions each. `runs/ulb-hgb/vN/report.md` lists the row count per bin.

### Explanations for investigators

<img src="docs/images/shap_example.png" alt="Bar chart of Shapley contributions for the highest-scored test transaction: V14 adds about 7.2 to the log-odds of fraud, V12, V4, V10 and V17 about 2 each, V8 slightly lowers it" width="480">

Each run of `ulb-hgb` explains its 10 highest-scored test transactions with Shapley values of the log-odds, estimated from 50 permutations against 200 background rows. For all 10, V14 contributes the most (+7.2 to +8.4), followed by V4, V12, V17 and V10. The values are exact on additive models and sum to the score's log-odds minus the base value, which the tests check.

### Velocity features (synthetic data)

ULB has no card id, so per-card velocity features cannot be built on it. On tabkit's seeded synthetic transactions, which have card ids and fraud that arrives in bursts, `make synth-eval` gives:

| Model (synthetic data, 5,000 test rows, 57 frauds) | PR-AUC (95% interval) | Recall @ 1% FPR | Total cost |
|---|---|---|---|
| HistGradientBoosting, raw columns | 0.046 (0.030 to 0.080) | 0.070 | 5395 |
| HistGradientBoosting + per-card velocity features | 0.669 (0.543 to 0.778) | 0.719 | 2040 |

This shows what the window features do when fraud is tied to an entity. It is not evidence about real fraud.

## How it works

```mermaid
flowchart LR
  DL[scripts/download_data.py] --> P[(data/raw/creditcard.parquet)]
  P --> D["ulb_creditcard dataset<br/>float32, Time to timestamp"]
  D --> V[tabkit: schema validation]
  V --> F["features: none or context_window"]
  F --> S["tabkit: temporal_holdout<br/>train 60% / calibration 15% / test 25%"]
  S -->|train| M["models: tabkit logreg, hgb, isolation_forest<br/>+ smote, autoencoder"]
  S -->|calibration| C[tabkit: Platt calibration]
  M --> C
  C --> T[tabkit: cost-minimising threshold]
  S -->|test| E[tabkit: metrics, bootstrap intervals, precision@N, PR-AUC per 6h]
  T --> E
  E --> X[shapley explainer]
  X --> R["runs/: report.md, metrics.json"]
  R --> RS[scripts/results.py: tables and figures]
```

Stages in plain boxes come from tabkit; the others live in `src/fraud_detection/` and register through `plugins: [fraud_detection.stages]` in each config.

| Stage | Name in config | What it does |
|---|---|---|
| Dataset | `ulb_creditcard` | Reads the OpenML parquet one column at a time as float32 (38 MB in memory) and maps `Time` onto a timestamp |
| Dataset | `ulb_sample` | Seeded ULB-shaped rows for tests and the offline CI run |
| Features | `context_window` | Transaction counts and mean amount over the previous 10 minutes and hour, the amount relative to that mean, hour of day; windows `[t - w, t)` only |
| Model | `smote` | SMOTE between preprocessing and the classifier inside an imbalanced-learn pipeline, so only the training slice is resampled |
| Model | `autoencoder` | scikit-learn MLP that reconstructs standardised rows through a 4-unit bottleneck; the reconstruction error is the anomaly score |
| Explain | `shapley` | Permutation-sampling Shapley values of the log-odds for the highest-scored rows, any model |

## Quick start

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), `make`, and SSH access to the private tabkit repository (uv installs it from `git@github.com:MAJIIDMN/tabkit.git`).

```bash
git clone git@github.com:MAJIIDMN/fraud-anomaly-detection.git
cd fraud-anomaly-detection
make setup        # uv sync: tabkit v0.1.2 with parquet and plots, imbalanced-learn, dev tools
make smoke        # three configs on the offline ULB-shaped sample, about 10 s
```

`make smoke` prints a comparison table and writes `runs/smoke/report.md`. It downloads nothing.

## Reproduce

```bash
make data         # downloads data/raw/creditcard.parquet (73 MB) and checks 284,807 rows
make eda          # class balance, temporal split, fraud per 6h -> runs/eda/eda.md
make eval         # 8 configs on the temporal holdout -> runs/eval/report.md (about 4 minutes)
make results      # README tables -> runs/results.md, docs/images/reliability.png, shap_example.png
make bench        # 6 candidates x 3 rolling folds -> runs/bench/report.md (about 2.5 minutes)
make synth-eval   # velocity features on synthetic data -> runs/synth/results.md
```

`make data` prints:

```text
downloaded https://data.openml.org/datasets/0000/1597/dataset_1597.pq -> data/raw/creditcard.parquet (sha256 b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d)
data/raw/creditcard.parquet: 284807 rows
```

Every run uses seed 0. Runs of `make eval` on the same data give the same tables. To fit one model and keep it as a numbered version with a model card:

```bash
make train CONFIG=configs/ulb-hgb.yaml    # writes runs/ulb-hgb/vN/: report.md, model_card.md, metrics.json, model.joblib
```

## Configuration

Each experiment is one YAML file in [configs/](configs/). Variants use `extends: ulb-logreg.yaml` and change only the stages that differ.

| Config | Model | Imbalance | Features |
|---|---|---|---|
| `ulb-logreg.yaml` | logistic regression (baseline) | class weights | none |
| `ulb-hgb-none.yaml` | HistGradientBoosting | none | none |
| `ulb-hgb.yaml` | HistGradientBoosting (main model, Shapley explanations) | class weights | none |
| `ulb-hgb-undersample.yaml` | HistGradientBoosting | 10 legitimate rows per fraud | none |
| `ulb-hgb-smote.yaml` | HistGradientBoosting | SMOTE to 1 fraud per 10 legitimate rows | none |
| `ulb-hgb-context.yaml` | HistGradientBoosting | class weights | context window |
| `ulb-iforest.yaml`, `ulb-autoencoder.yaml` | anomaly detectors, no labels | none | none |
| `ulb-lightgbm.yaml` | LightGBM (needs the `lightgbm` extra; not run here) | class weights | none |
| `bench-ulb.yaml` | six candidates over rolling folds | | |
| `synth-hgb.yaml`, `synth-hgb-velocity.yaml` | synthetic data, without and with per-card velocity | class weights | none / window |

Shared settings in `ulb-logreg.yaml`:

| Key | Value | Why |
|---|---|---|
| `split` | `temporal_holdout`, calibration 0.15, test 0.25 | train on the past, test on the future |
| `calibration` | `sigmoid` (Platt) | the calibration slice has 38 frauds; two parameters overfit less than isotonic steps |
| `evaluation.costs` | `fn: 112, fp: 5, tp: 5` | a missed fraud costs the mean training-slice fraud amount; a review costs 5 |
| `evaluation.capacity` | 10 per `1h` | precision@N for a review team |
| `evaluation.stability_period` | `6h` | the data spans two days, so months do not apply |

Override any key from the command line, for example `uv run tabkit train -c configs/ulb-hgb.yaml -o evaluation.costs.fn=250 -o calibration.impl=isotonic`. No environment variables or API keys are needed. tabkit's [README](https://github.com/MAJIIDMN/tabkit#configuration) documents every key.

## Data

The main dataset is the ULB credit card fraud data, downloaded from [OpenML 1597](https://www.openml.org/d/1597) by `make data` into `data/raw/` (ignored by git):

- 284,807 transactions by European cardholders over two days in September 2013, 492 frauds (0.172%).
- `V1` to `V28` are PCA components of confidential features; `Amount` and `Time` (seconds since the first row) are raw.
- OpenML lists the licence as "Public". The Kaggle original is listed under the Open Data Commons DbCL 1.0 by a third-party benchmark. This repository does not redistribute the data.

| Slice (from `make eda`) | Rows | Frauds | Fraud rate | Time |
|---|---|---|---|---|
| train | 170,882 | 360 | 0.211% | Sep 1 00:00 to Sep 2 09:26 |
| calibration | 42,723 | 38 | 0.089% | Sep 2 09:26 to 14:42 |
| test | 71,202 | 94 | 0.132% | Sep 2 14:42 to 23:59 |

Fraud is 3 to 5 times more frequent between midnight and 6:00 (0.446% and 0.595%) than between noon and 18:00 (0.152% and 0.127%). [data/README.md](data/README.md) has the file checksum, the citation, the timestamp assumption, and notes on IEEE-CIS and PaySim, which are too large for the build machine.

## Repository layout

```text
configs/                 ULB, synthetic and bench configs (YAML)
data/README.md           sources, licenses, checksum; downloads land in data/raw/ (ignored)
docs/images/             reliability.png, shap_example.png (written by make results)
scripts/
  download_data.py       OpenML parquet -> data/raw/creditcard.parquet
  eda.py                 runs/eda/eda.md
  results.py             runs/results.md and the figures
src/fraud_detection/
  stages.py              imports every module below so configs can name the stages
  data.py                ulb_creditcard and ulb_sample datasets
  features.py            context_window features
  models.py              smote wrapper, autoencoder
  explain.py             shapley explainer
  eda.py, results.py     EDA summary and README tables
tests/unit, tests/integration
```

## Development

```bash
make lint test    # ruff check + format check, then pytest (33 passed, 1 skipped without lightgbm; about 30 s)
make hooks        # install the pre-commit hooks
```

The integration tests run every config end to end on the offline sample, and the unit tests check that the context features ignore row order and future rows, that SMOTE only resamples during fit, and that the Shapley values are exact on an additive model. CI runs lint, tests and `make smoke`; it loads a deploy key so uv can fetch the private tabkit repository.

To add a stage, register it with one of tabkit's registries in a module under `src/fraud_detection/`, import that module in `stages.py`, and name it in a config. A change every project would want belongs in tabkit with a new tag; this repository then bumps the tag in `pyproject.toml`.

## Design decisions

- **Data loading:** the OpenML parquet read as float32, not the ARFF through `fetch_openml`, to keep the frame at 38 MB on an 836 MiB machine. tabkit v0.1.1 was released so schema validation keeps float32 columns.
- **Gradient boosting:** scikit-learn's HistGradientBoosting instead of LightGBM, which is not installed on the build machine. With `uv sync --extra lightgbm`, `make train CONFIG=configs/ulb-lightgbm.yaml` runs the same pipeline with LightGBM.
- **SMOTE:** a model wrapper rather than an imbalance stage, because tabkit's imbalance stage can only weight rows. Resampling inside the pipeline's `fit` keeps calibration and test rows untouched.
- **Autoencoder:** scikit-learn's MLPRegressor, so no deep learning library is needed.
- **Explanations:** own permutation-sampling Shapley values instead of the shap package, whose numba dependency is too heavy for the build machine.
- **Features:** global context windows on ULB and per-card velocity on synthetic data, because ULB has no entity column.
- **Costs:** a constant cost matrix from the training slice; amount-dependent costs are on the roadmap.

## Limitations

- Two days of data: the test slice covers 9 hours and 94 frauds, the calibration slice 38. Intervals are wide and the threshold is chosen on few positives.
- The timestamp anchor (2013-09-01 00:00) is an assumption; hour-of-day features assume `Time = 0` is midnight.
- The PCA features are anonymised, so explanations name components (V14), not business concepts.
- The cost matrix is an assumption: 112 per missed fraud, 5 per review. Real costs depend on the amount, chargeback rules and customer friction.
- No LightGBM, XGBoost or shap results: they were not installed on the 836 MiB build machine.
- The velocity-feature gain is measured on synthetic data only.

## Roadmap

- [x] Week 1: EDA, temporal split, logistic baseline, evaluation harness
- [x] Week 2: context features, gradient boosting, class weights vs undersampling vs SMOTE, Isolation Forest and autoencoder
- [x] Week 3: cost-based threshold, calibration, per-transaction Shapley values, results report
- [ ] LightGBM and XGBoost runs (`lightgbm` extra) on a larger machine
- [ ] TreeSHAP with the shap package, compared with the sampled values
- [ ] Amount-dependent costs (a missed fraud costs its amount)
- [ ] Review-capacity simulation with a sweep of N, and a scoring API with an investigator dashboard (stretch)
- [ ] IEEE-CIS with per-card velocity features on a machine with more memory

## Getting help

Open an issue on the repository for questions and bug reports. For changes to the shared pipeline stages, open them against tabkit.

## License

The code is MIT ([LICENSE](LICENSE)). The ULB data is not included; see [Data](#data) for its terms.

## Citation

The dataset:

```bibtex
@inproceedings{dalpozzolo2015calibrating,
  title     = {Calibrating Probability with Undersampling for Unbalanced Classification},
  author    = {Dal Pozzolo, Andrea and Caelen, Olivier and Johnson, Reid A. and Bontempi, Gianluca},
  booktitle = {IEEE Symposium Series on Computational Intelligence and Data Mining (CIDM)},
  year      = {2015}
}
```

The Shapley sampling method: Strumbelj and Kononenko, *Explaining prediction models and individual predictions with feature contributions*, Knowledge and Information Systems, 2014.
