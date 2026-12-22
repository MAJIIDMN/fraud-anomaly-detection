import numpy as np
import pandas as pd
from tabkit.core.registry import MODELS

import fraud_detection.stages  # noqa: F401

COLUMNS = [f"x{i}" for i in range(6)]


def correlated(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    x = np.hstack([z, z, z]) + 0.05 * rng.normal(size=(n, 6))
    return pd.DataFrame(x, columns=COLUMNS)


def build():
    spec = {"impl": "autoencoder", "hidden": [4, 2, 4], "max_iter": 200}
    return MODELS.create(spec, numeric=COLUMNS, categorical=[], seed=0)


def test_rows_off_the_learned_structure_score_higher():
    train = correlated(2000, seed=0)
    model = build().fit(train, np.zeros(len(train), dtype=int))
    inliers = correlated(200, seed=1)
    # Same scale, but the copies of each latent variable disagree.
    outliers = pd.DataFrame(np.random.default_rng(2).normal(size=(200, 6)), columns=COLUMNS)

    s_in, s_out = model.predict_proba(inliers), model.predict_proba(outliers)

    assert np.median(s_out) > np.quantile(s_in, 0.95)
    assert ((s_in >= 0) & (s_in < 1)).all()


def test_labels_and_weights_are_ignored():
    train = correlated(500, seed=0)
    y = np.random.default_rng(0).integers(0, 2, len(train))
    a = build().fit(train, np.zeros(len(train), dtype=int)).predict_proba(train)
    b = build().fit(train, y, np.full(len(train), 3.0)).predict_proba(train)
    np.testing.assert_allclose(a, b)
