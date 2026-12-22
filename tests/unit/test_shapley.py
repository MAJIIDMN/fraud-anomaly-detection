import numpy as np
import pandas as pd
from tabkit.core.registry import DATASETS, EXPLAIN, MODELS

import fraud_detection.stages  # noqa: F401
from fraud_detection.data import FEATURE_COLUMNS
from fraud_detection.explain import shapley_values

COLUMNS = ["a", "b", "c"]


class Additive:
    """f(x) = 2a - b + 0.5c, so the exact Shapley value of j is w_j (x_j - background_j)."""

    weights = np.array([2.0, -1.0, 0.5])

    def __call__(self, frame):
        return frame[COLUMNS].to_numpy() @ self.weights


def test_values_are_exact_on_an_additive_function_with_one_background_row():
    x = pd.DataFrame([[1.0, 2.0, 3.0]], columns=COLUMNS)
    background = pd.DataFrame([[0.0, 1.0, 1.0]], columns=COLUMNS)

    phi, base = shapley_values(Additive(), x, background, COLUMNS, permutations=8, seed=0)

    np.testing.assert_allclose(phi[0], [2.0, -1.0, 1.0])
    np.testing.assert_allclose(base, [-0.5])


def nonlinear(frame):
    a, b, c = (frame[k].to_numpy() for k in COLUMNS)
    return np.tanh(a * b) + c**2


def test_contributions_plus_base_equal_the_prediction_for_a_nonlinear_function():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(4, 3)), columns=COLUMNS)
    background = pd.DataFrame(rng.normal(size=(50, 3)), columns=COLUMNS)

    phi, base = shapley_values(nonlinear, x, background, COLUMNS, permutations=30, seed=1)

    np.testing.assert_allclose(phi.sum(axis=1) + base, nonlinear(x), atol=1e-9)


def test_stage_explains_the_highest_scored_rows_in_log_odds():
    frame = DATASETS.create({"impl": "ulb_sample", "n_rows": 3000, "fraud_rate": 0.03}).load()
    y = frame["Class"].to_numpy()
    model = MODELS.create({"impl": "logreg"}, numeric=FEATURE_COLUMNS, categorical=[]).fit(frame, y)
    spec = {"impl": "shapley", "top_rows": 3, "permutations": 20, "background": 50}

    out = EXPLAIN.create(spec).explain(model, frame, y, FEATURE_COLUMNS)

    scores = model.predict_proba(frame)
    assert [r["row"] for r in out["rows"]] == list(frame.index[np.argsort(-scores)[:3]])
    assert len(out["importance"]) == len(FEATURE_COLUMNS)
    top = out["rows"][0]
    logit = np.log(top["score"] / (1 - top["score"]))
    assert abs(top["base"] + sum(top["all"].values()) - logit) < 1e-6
    # The sample shifts fraud on V14, V12, V17, V10, V4 and V11; one of them should lead.
    assert out["importance"][0]["feature"] in {"V14", "V12", "V17", "V10", "V4", "V11", "Amount"}
