"""Dataset stages: the ULB credit card data from its OpenML parquet, and a ULB-shaped sample."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tabkit.core.registry import DATASETS

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = [*V_COLUMNS, "Amount"]


def to_frame(seconds: np.ndarray, features: dict[str, np.ndarray], label: np.ndarray, anchor: str):
    """Assemble the project layout: id, timestamp, V1..V28 and Amount as float32, Class as int."""
    frame = pd.DataFrame(
        {
            "transaction_id": np.arange(len(seconds)),
            "timestamp": pd.Timestamp(anchor) + pd.to_timedelta(seconds, unit="s"),
        }
    )
    for col in FEATURE_COLUMNS:
        frame[col] = np.asarray(features[col], dtype=np.float32)
    frame["Class"] = np.asarray(label, dtype=np.int8)
    return frame


class UlbParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Path = Path("data/raw/creditcard.parquet")
    anchor: str = Field(
        "2013-09-01", description="Timestamp of Time = 0; OpenML only says September 2013."
    )


class UlbCreditCard:
    def __init__(self, params: UlbParams):
        self.p = params

    def load(self) -> pd.DataFrame:
        import pyarrow.parquet as pq

        if not self.p.path.exists():
            raise FileNotFoundError(f"{self.p.path} not found; run `make data` to download it")
        source = pq.ParquetFile(self.p.path)

        def read(col: str) -> np.ndarray:
            # One column at a time keeps the float64 peak to a single column.
            return source.read(columns=[col]).column(0).to_numpy()

        features = {col: read(col).astype(np.float32) for col in FEATURE_COLUMNS}
        label = np.asarray(read("Class"), dtype=str).astype(np.int8)
        return to_frame(read("Time"), features, label, self.p.anchor)


@DATASETS.register("ulb_creditcard", UlbParams)
def ulb_creditcard(params: UlbParams) -> UlbCreditCard:
    """ULB credit card fraud (OpenML 1597) from data/raw, float32, Time mapped to a timestamp."""
    return UlbCreditCard(params)


class SampleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_rows: int = Field(20_000, ge=100, le=300_000)
    fraud_rate: float = Field(0.01, gt=0, lt=0.5)
    seed: int = 0
    anchor: str = "2013-09-01"


class UlbSample:
    """Seeded rows shaped like ULB: two days, fraud shifted on a few V columns and on Amount."""

    SHIFTS = {"V14": -4.0, "V12": -3.0, "V17": -3.0, "V10": -2.0, "V4": 2.5, "V11": 2.0}

    def __init__(self, params: SampleParams):
        self.p = params

    def load(self) -> pd.DataFrame:
        p = self.p
        rng = np.random.default_rng(p.seed)
        seconds = np.sort(rng.uniform(0, 2 * 86_400, p.n_rows)).round()
        label = np.zeros(p.n_rows, dtype=np.int8)
        label[rng.choice(p.n_rows, round(p.n_rows * p.fraud_rate), replace=False)] = 1
        features = {col: rng.normal(0, 1, p.n_rows) for col in V_COLUMNS}
        # Partial shifts so the classes overlap and no single column separates them.
        strength = rng.uniform(0, 1, p.n_rows) * label
        for col, shift in self.SHIFTS.items():
            features[col] = features[col] + shift * strength
        features["Amount"] = rng.lognormal(3.5 + 0.8 * label, 1.2, p.n_rows).round(2)
        return to_frame(seconds, features, label, p.anchor)


@DATASETS.register("ulb_sample", SampleParams)
def ulb_sample(params: SampleParams) -> UlbSample:
    """Seeded ULB-shaped rows for tests and the offline CI run."""
    return UlbSample(params)
