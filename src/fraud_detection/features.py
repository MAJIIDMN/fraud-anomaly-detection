"""Context window features for data without an entity column (ULB has no card id).

Each row sees only transactions with a strictly earlier timestamp, in windows [t - w, t), over
the whole stream: recent traffic volume and the recent amount level the row is compared with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tabkit.core.registry import FEATURES
from tabkit.core.schema import DataSchema, Features


class ContextParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field("Amount", description="Numeric column whose recent mean is tracked.")
    windows: list[str] = Field(
        default_factory=lambda: ["10min", "1h"], description="pandas offsets."
    )
    calendar: bool = Field(True, description="Add hour of day.")


class ContextWindow:
    def __init__(self, params: ContextParams):
        self.p = params

    def transform(self, frame: pd.DataFrame, schema: DataSchema) -> Features:
        if not schema.time:
            raise ValueError("context_window features need schema.time")
        time, value = schema.time, self.p.value
        stem = value.lower()
        ordered = frame[[time, value]].sort_values(time, kind="stable")
        feats = pd.DataFrame(index=ordered.index)
        for w in self.p.windows:
            rolled = ordered.rolling(w, on=time, closed="left")[value]
            mean = rolled.mean().to_numpy()
            feats[f"tx_count_{w}"] = rolled.count().fillna(0).to_numpy()
            feats[f"{stem}_mean_{w}"] = mean
            feats[f"{stem}_vs_mean_{w}"] = ordered[value].to_numpy() / np.where(
                mean > 0, mean, np.nan
            )
        if self.p.calendar:
            feats["hour"] = ordered[time].dt.hour + ordered[time].dt.minute / 60
        out = frame.join(feats.astype("float32"))
        added = list(feats.columns)
        return Features(out, [*schema.numeric, *added], list(schema.categorical))


@FEATURES.register("context_window", ContextParams)
def context_window(params: ContextParams) -> ContextWindow:
    """Global traffic counts, recent mean amount and hour of day, from strictly earlier rows only."""
    return ContextWindow(params)
