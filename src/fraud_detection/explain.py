"""Per-transaction Shapley values by permutation sampling (Strumbelj and Kononenko, 2014).

Model-agnostic and numpy-only, so it runs where the shap package (numba, llvmlite) is too heavy.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tabkit.core.registry import EXPLAIN
from tabkit.core.stages import Model


def shapley_values(
    predict: Callable[[pd.DataFrame], np.ndarray],
    rows: pd.DataFrame,
    background: pd.DataFrame,
    columns: list[str],
    permutations: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Shapley value estimates, shape (n_rows, n_columns), and each row's base value.

    For every permutation, a random background row is turned into the explained row one column
    at a time in permutation order; each column is credited with the change in prediction it
    causes. Contributions plus the base (the mean prediction of the drawn background rows) equal
    the row's prediction exactly.
    """
    rng = np.random.default_rng(seed)
    d = len(columns)
    phi = np.zeros((len(rows), d))
    base = np.zeros(len(rows))
    # mask[k, j]: on step k of a path, column j already holds the explained row's value.
    steps = np.arange(d + 1)[:, None]
    for i in range(len(rows)):
        x = rows.iloc[i]
        orders = np.array([rng.permutation(d) for _ in range(permutations)])
        drawn = background.iloc[rng.integers(0, len(background), permutations)]
        paths = {}
        for j, col in enumerate(columns):
            rank = np.argsort(orders, axis=1)[:, j]
            switched = steps > rank[None, :]
            paths[col] = np.where(switched, x[col], drawn[col].to_numpy()[None, :]).T.ravel()
        preds = predict(pd.DataFrame(paths)).reshape(permutations, d + 1)
        gains = np.diff(preds, axis=1)
        for p in range(permutations):
            phi[i, orders[p]] += gains[p]
        phi[i] /= permutations
        base[i] = preds[:, 0].mean()
    return phi, base


class ShapleyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_rows: int = Field(10, ge=1, description="Highest-scored rows to explain.")
    top_features: int = Field(4, ge=1, description="Contributions listed per row.")
    permutations: int = Field(50, ge=1)
    background: int = Field(200, ge=1, description="Rows sampled from the slice as background.")
    seed: int = 0


class Shapley:
    def __init__(self, params: ShapleyParams):
        self.p = params

    def explain(
        self, model: Model, frame: pd.DataFrame, y: np.ndarray, columns: list[str]
    ) -> dict[str, Any]:
        p = self.p

        def log_odds(part: pd.DataFrame) -> np.ndarray:
            s = np.clip(np.asarray(model.predict_proba(part), dtype=float), 1e-12, 1 - 1e-12)
            return np.log(s / (1 - s))

        scores = np.asarray(model.predict_proba(frame), dtype=float)
        top = np.argsort(-scores, kind="stable")[: p.top_rows]
        background = frame[columns].sample(min(p.background, len(frame)), random_state=p.seed)
        phi, base = shapley_values(
            log_odds, frame[columns].iloc[top], background, columns, p.permutations, p.seed
        )
        mean_abs = np.abs(phi).mean(axis=0)
        importance = [
            {"feature": columns[j], "mean": float(mean_abs[j]), "std": None}
            for j in np.argsort(-mean_abs, kind="stable")
        ]
        rows = []
        for k, i in enumerate(top):
            order = np.argsort(-np.abs(phi[k]), kind="stable")
            rows.append(
                {
                    "row": int(frame.index[i]),
                    "score": float(scores[i]),
                    "base": float(base[k]),
                    "top": [
                        {"feature": columns[j], "contribution": float(phi[k, j])}
                        for j in order[: p.top_features]
                    ],
                    "all": {columns[j]: float(phi[k, j]) for j in range(len(columns))},
                }
            )
        return {
            "method": f"Shapley values of the raw score's log-odds by permutation sampling "
            f"({p.permutations} permutations, {len(background)} background rows), mean absolute "
            f"value over the {len(top)} highest-scored test rows",
            "importance": importance,
            "rows": rows,
        }


@EXPLAIN.register("shapley", ShapleyParams)
def shapley(params: ShapleyParams) -> Shapley:
    """Per-transaction Shapley values (log-odds) for the highest-scored rows; any model."""
    return Shapley(params)
