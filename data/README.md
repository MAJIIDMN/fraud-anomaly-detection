# Data

Nothing in this folder is committed except this file.

## ULB credit card fraud (main dataset)

`make data` runs [scripts/download_data.py](../scripts/download_data.py), which downloads the
OpenML parquet file of dataset [1597](https://www.openml.org/d/1597) into
`data/raw/creditcard.parquet` (73 MB) and checks that it holds 284,807 rows.

| Fact | Value |
|---|---|
| Source | [OpenML 1597 "creditcard"](https://www.openml.org/d/1597), originally [Kaggle mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Authors | Andrea Dal Pozzolo, Olivier Caelen, Gianluca Bontempi (Worldline and ULB Machine Learning Group) |
| Rows | 284,807 card transactions by European cardholders over two days in September 2013; 492 frauds (0.172%) |
| Columns | `Time` (seconds since the first row), `V1`..`V28` (PCA components; the original features are confidential), `Amount`, `Class` (1 = fraud) |
| File | `https://data.openml.org/datasets/0000/1597/dataset_1597.pq`, sha256 `b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d` (downloaded 2026-12-22) |
| License | OpenML lists the licence as **"Public"**. The Kaggle original is listed under the [Open Data Commons DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) by [amazon-science/fraud-dataset-benchmark](https://github.com/amazon-science/fraud-dataset-benchmark); tabkit's data notes say ODbL 1.0. Check the Kaggle page before redistributing. This repo does not redistribute the data |
| Citation | Dal Pozzolo, Caelen, Johnson and Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE CIDM 2015 |

The `ulb_creditcard` dataset stage reads the file one column at a time as float32 (38 MB in
memory instead of 73 MB) and adds two columns:

- `timestamp`: `2013-09-01 00:00:00` plus `Time` seconds. The anchor date is an assumption: the
  source only says September 2013, so hour-of-day features assume `Time = 0` is midnight.
- `transaction_id`: the row number.

There is no card, customer, device or merchant id, so per-card velocity features cannot be built
on this dataset (see the synthetic set below).

## tabkit synthetic transactions (velocity features)

`configs/synth-*.yaml` use tabkit's seeded generator (MIT, generated in memory, nothing
downloaded): 20,000 transactions over 180 days on 800 cards, 1.5% fraud in bursts. It has card
ids, so it is where per-card velocity features are measured. Numbers on it test the method, not
real fraud.

## ULB-shaped sample (tests and CI)

The `ulb_sample` dataset stage generates seeded rows with the ULB columns over two days, with
fraud shifted on a few V columns and on `Amount`. Tests and `make smoke` use it, so CI never
downloads anything.

## Larger datasets (not used here)

Both are too large for the 836 MiB VPS this project was built on. They would need a per-entity
config and a converted time column.

| Dataset | Size | License / terms | Notes |
|---|---|---|---|
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) | 590k transactions, 400+ columns | Kaggle competition rules (no redistribution) | `TransactionDT` is seconds from a reference point; `card1` can serve as the entity |
| [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | 6.3M rows | see the Kaggle dataset page | `step` is an hour index; `nameOrig` as the entity |
