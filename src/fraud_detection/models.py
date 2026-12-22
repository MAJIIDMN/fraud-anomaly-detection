"""Model stages: SMOTE around a tabkit model, and an autoencoder anomaly detector."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tabkit.core.registry import MODELS
from tabkit.models import SklearnModel


class SmoteParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base: Literal["hgb", "logreg"] = "hgb"
    base_params: dict[str, Any] = Field(default_factory=dict)
    sampling_strategy: float = Field(
        0.1, gt=0, le=1, description="Positives per negative after SMOTE."
    )
    k_neighbors: int = Field(5, ge=1)


class SmoteModel(SklearnModel):
    """The base pipeline with SMOTE between preprocessing and the classifier.

    imblearn runs samplers only inside fit, so calibration and test rows are never resampled.
    """

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> SmoteModel:
        if sample_weight is not None:
            raise ValueError(
                "SMOTE creates rows that have no weight; use imbalance: {impl: none} with it"
            )
        return super().fit(X, y)


@MODELS.register("smote", SmoteParams)
def smote(
    params: SmoteParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> SmoteModel:
    """SMOTE oversampling of the training slice inside a hgb or logreg pipeline (numeric columns)."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline

    if categorical:
        raise ValueError("SMOTE interpolates between rows; give it numeric columns only")
    base = MODELS.create(
        {"impl": params.base, **params.base_params}, numeric=numeric, categorical=[], seed=seed
    )
    steps = base.pipeline.named_steps
    sampler = SMOTE(
        sampling_strategy=params.sampling_strategy,
        k_neighbors=params.k_neighbors,
        random_state=seed,
    )
    pipe = Pipeline([("prep", steps["prep"]), ("smote", sampler), ("model", steps["model"])])
    return SmoteModel(pipe, base.columns)
