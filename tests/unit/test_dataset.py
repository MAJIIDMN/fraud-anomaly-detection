import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tabkit.core.registry import DATASETS

import fraud_detection.stages  # noqa: F401
from fraud_detection.data import V_COLUMNS


def write_fixture(path, n=6):
    columns = {"Time": pa.array([0.0, 0.0, 1.0, 3600.0, 86400.0, 172792.0][:n])}
    for col in V_COLUMNS:
        columns[col] = pa.array(np.linspace(-1, 1, n))
    columns["Amount"] = pa.array([149.62, 2.69, 378.66, 0.0, 10.0, 1.0][:n])
    columns["Class"] = pa.array(["0", "0", "1", "0", "1", "0"][:n]).dictionary_encode()
    pq.write_table(pa.table(columns), path)


def test_ulb_loader_reads_float32_and_maps_seconds_to_timestamps(tmp_path):
    path = tmp_path / "creditcard.parquet"
    write_fixture(path)

    frame = DATASETS.create({"impl": "ulb_creditcard", "path": str(path)}).load()

    assert list(frame.columns) == ["transaction_id", "timestamp", *V_COLUMNS, "Amount", "Class"]
    assert all(frame[c].dtype == np.float32 for c in [*V_COLUMNS, "Amount"])
    assert frame["Class"].tolist() == [0, 0, 1, 0, 1, 0]
    assert frame["timestamp"].tolist() == [
        pd.Timestamp("2013-09-01 00:00:00"),
        pd.Timestamp("2013-09-01 00:00:00"),
        pd.Timestamp("2013-09-01 00:00:01"),
        pd.Timestamp("2013-09-01 01:00:00"),
        pd.Timestamp("2013-09-02 00:00:00"),
        pd.Timestamp("2013-09-02 23:59:52"),
    ]
    assert frame["transaction_id"].is_unique


def test_ulb_loader_points_to_the_download_script_when_the_file_is_missing(tmp_path):
    loader = DATASETS.create({"impl": "ulb_creditcard", "path": str(tmp_path / "none.parquet")})
    with pytest.raises(FileNotFoundError, match="make data"):
        loader.load()


def test_sample_has_the_ulb_layout_and_requested_fraud_rate():
    frame = DATASETS.create({"impl": "ulb_sample", "n_rows": 5000, "fraud_rate": 0.02}).load()

    assert list(frame.columns) == ["transaction_id", "timestamp", *V_COLUMNS, "Amount", "Class"]
    assert len(frame) == 5000
    assert frame["Class"].sum() == 100
    assert frame["timestamp"].is_monotonic_increasing
    assert frame["timestamp"].max() - frame["timestamp"].min() <= pd.Timedelta(days=2)
    assert frame["V14"].dtype == np.float32
