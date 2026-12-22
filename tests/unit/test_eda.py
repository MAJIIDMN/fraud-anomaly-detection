import pandas as pd

from fraud_detection.eda import render, summarize


def frame():
    times = pd.Timestamp("2013-09-01") + pd.to_timedelta(range(0, 48 * 3600, 3600), unit="s")
    label = [1 if h in (2, 3, 40) else 0 for h in range(48)]
    amount = [100.0 if y else 10.0 for y in label]
    amount[40] = 400.0
    return pd.DataFrame({"timestamp": times, "Amount": amount, "Class": label})


def test_summary_counts_frauds_per_period_and_uses_train_slice_for_the_cost():
    s = summarize(frame(), period="12h", calibration=0.25, test=0.25)

    assert s["rows"] == 48
    assert s["frauds"] == 3
    assert s["per_period"] == [
        {"start": "2013-09-01 00:00:00", "rows": 12, "frauds": 2, "rate": 2 / 12},
        {"start": "2013-09-01 12:00:00", "rows": 12, "frauds": 0, "rate": 0.0},
        {"start": "2013-09-02 00:00:00", "rows": 12, "frauds": 0, "rate": 0.0},
        {"start": "2013-09-02 12:00:00", "rows": 12, "frauds": 1, "rate": 1 / 12},
    ]
    # The hour-40 fraud (amount 400) is in the test slice, so it must not move the cost.
    assert s["train_mean_fraud_amount"] == 100.0
    assert s["split"]["test"] == {"rows": 12, "frauds": 1}


def test_render_names_the_key_numbers():
    text = render(summarize(frame(), period="12h", calibration=0.25, test=0.25))
    assert "48 rows" in text
    assert "3 frauds" in text
    assert "| 2013-09-01 00:00:00 | 12 | 2 |" in text
