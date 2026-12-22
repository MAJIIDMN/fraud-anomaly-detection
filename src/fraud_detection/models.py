"""Model stages: SMOTE around a tabkit model, and an autoencoder anomaly detector."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.exceptions import ConvergenceWarning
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


class AutoencoderParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hidden: list[int] = Field(default_factory=lambda: [16, 4, 16], description="Layer sizes.")
    max_iter: int = Field(30, ge=1, description="Training epochs.")
    max_rows: int | None = Field(
        50_000, ge=100, description="Seeded subsample of training rows; None uses all."
    )
    alpha: float = Field(1e-4, ge=0, description="L2 penalty.")


class Autoencoder:
    """Learns to reproduce standardised rows through a bottleneck, without labels.

    The anomaly score is the mean squared reconstruction error e, reported as e / (1 + e) so it
    lies in [0, 1) with the same ranking; calibration turns it into a probability.
    """

    def __init__(self, params: AutoencoderParams, columns: list[str], seed: int):
        self.p, self.columns, self.seed = params, columns, seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None):
        from sklearn.impute import SimpleImputer
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rows = X[self.columns]
        if self.p.max_rows and len(rows) > self.p.max_rows:
            rows = rows.sample(self.p.max_rows, random_state=self.seed)
        self.prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        z = self.prep.fit_transform(rows)
        self.net = MLPRegressor(
            hidden_layer_sizes=tuple(self.p.hidden),
            alpha=self.p.alpha,
            max_iter=self.p.max_iter,
            random_state=self.seed,
        )
        with warnings.catch_warnings():
            # A capped epoch budget is the point; the convergence warning is expected.
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(z, z)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = self.prep.transform(X[self.columns])
        err = ((self.net.predict(z) - z) ** 2).mean(axis=1)
        return err / (1 + err)


@MODELS.register("autoencoder", AutoencoderParams)
def autoencoder(
    params: AutoencoderParams, numeric: list[str], categorical: list[str], seed: int = 0
) -> Autoencoder:
    """Unsupervised MLP autoencoder; the score is the reconstruction error of each row."""
    if categorical:
        raise ValueError("the autoencoder takes numeric columns only")
    return Autoencoder(params, numeric, seed)
