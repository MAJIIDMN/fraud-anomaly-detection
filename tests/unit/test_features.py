import numpy as np
import pandas as pd
from tabkit.core.registry import DATASETS, FEATURES
from tabkit.core.schema import DataSchema

import fraud_detection.stages  # noqa: F401

SCHEMA = DataSchema(target="Class", time="timestamp", id="transaction_id", numeric=["Amount"])
SPEC = {"impl": "context_window", "windows": ["10min", "1h"]}


def featurize(frame):
    return FEATURES.create(SPEC).transform(frame, SCHEMA)


def tiny():
    t0 = pd.Timestamp("2013-09-01 05:00")
    offsets = [0, 0, 30, 600, 3000, 3700]
    return pd.DataFrame(
        {
            "transaction_id": range(6),
            "timestamp": [t0 + pd.Timedelta(seconds=s) for s in offsets],
            "Amount": [10.0, 30.0, 20.0, 40.0, 100.0, 5.0],
            "Class": [0, 0, 1, 0, 0, 0],
        }
    )


def test_counts_and_means_use_only_strictly_earlier_rows():
    f = featurize(tiny()).frame

    assert f["tx_count_10min"].tolist() == [0, 0, 2, 3, 0, 0]
    assert f["tx_count_1h"].tolist() == [0, 0, 2, 3, 4, 2]
    # Windows are [t - w, t). Row 3 (t=600s): the 1h window holds rows 0-2, mean amount 20 -> ratio 40 / 20.
    assert f.loc[3, "amount_mean_1h"] == 20.0
    assert f.loc[3, "amount_vs_mean_1h"] == 2.0
    assert np.isnan(f.loc[0, "amount_vs_mean_1h"])
    assert f["hour"].tolist()[:2] == [5.0, 5.0]


def test_declares_the_added_columns_as_numeric_features():
    feats = featurize(tiny())
    assert feats.numeric[0] == "Amount"
    assert {"tx_count_10min", "amount_vs_mean_1h", "hour"} <= set(feats.numeric)


def sample():
    return DATASETS.create({"impl": "ulb_sample", "n_rows": 2000}).load()


def test_row_order_does_not_change_any_feature():
    frame = sample()
    shuffled = frame.sample(frac=1, random_state=3)

    a = featurize(frame).frame.set_index("transaction_id").sort_index()
    b = featurize(shuffled).frame.set_index("transaction_id").sort_index()

    pd.testing.assert_frame_equal(a, b)


def test_editing_future_rows_leaves_past_features_unchanged():
    frame = sample()
    cut = frame["timestamp"].quantile(0.6)
    edited = frame.copy()
    future = edited["timestamp"] >= cut
    edited.loc[future, "Amount"] = 1e6
    edited = pd.concat([edited, edited[future]], ignore_index=True)

    added = [c for c in featurize(frame).numeric if c != "Amount"]
    a = featurize(frame).frame.loc[~future, added]
    b = featurize(edited).frame.loc[: len(frame) - 1].loc[~future, added]

    pd.testing.assert_frame_equal(a, b)
