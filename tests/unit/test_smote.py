import numpy as np
import pytest
from tabkit.core.registry import DATASETS, MODELS

import fraud_detection.stages  # noqa: F401
from fraud_detection.data import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def sample():
    frame = DATASETS.create({"impl": "ulb_sample", "n_rows": 3000, "fraud_rate": 0.03}).load()
    return frame, frame["Class"].to_numpy()


def build(spec, categorical=()):
    return MODELS.create(spec, numeric=FEATURE_COLUMNS, categorical=list(categorical), seed=0)


def test_smote_balances_training_so_scores_rise_above_the_prevalence(sample):
    frame, y = sample
    plain = build({"impl": "logreg"}).fit(frame, y)
    smote = build({"impl": "smote", "base": "logreg", "sampling_strategy": 1.0}).fit(frame, y)

    # Fit on the 3% prevalence, the plain model's mean score stays near it; trained on SMOTE's
    # balanced rows, the same model scores far higher on the same rows.
    assert plain.predict_proba(frame).mean() < 0.06
    assert smote.predict_proba(frame).mean() > 3 * plain.predict_proba(frame).mean()


def test_scoring_returns_one_score_per_input_row(sample):
    frame, y = sample
    model = build({"impl": "smote", "base": "hgb", "base_params": {"max_iter": 20}}).fit(frame, y)

    scores = model.predict_proba(frame.iloc[:7])

    assert scores.shape == (7,)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_rejects_sample_weights_because_resampled_rows_have_none(sample):
    frame, y = sample
    model = build({"impl": "smote", "base": "logreg"})
    with pytest.raises(ValueError, match="imbalance: \\{impl: none\\}"):
        model.fit(frame, y, np.ones(len(y)))


def test_rejects_categorical_columns():
    with pytest.raises(ValueError, match="numeric"):
        build({"impl": "smote", "base": "logreg"}, categorical=["channel"])
