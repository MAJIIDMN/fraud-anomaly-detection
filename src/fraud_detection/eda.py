"""Exploratory summary of the fraud data, computed on the same temporal split the models use."""

from __future__ import annotations

from typing import Any

import pandas as pd
from tabkit.core.schema import DataSchema
from tabkit.split import Fractions, TemporalHoldout


def summarize(
    frame: pd.DataFrame,
    time: str = "timestamp",
    target: str = "Class",
    amount: str = "Amount",
    period: str = "6h",
    calibration: float = 0.15,
    test: float = 0.25,
) -> dict[str, Any]:
    y = frame[target].astype(int)
    grouped = frame.assign(_y=y).groupby(pd.Grouper(key=time, freq=period))["_y"]
    per_period = [
        {"start": str(start), "rows": int(n), "frauds": int(k), "rate": float(k / n) if n else 0.0}
        for (start, n), k in zip(grouped.size().items(), grouped.sum(), strict=True)
    ]
    schema = DataSchema(target=target, time=time, numeric=[amount])
    split = TemporalHoldout(Fractions(calibration=calibration, test=test)).split(frame, schema)
    train = split.train
    by_class = frame.groupby(y)[amount].describe(percentiles=[0.5, 0.95])
    return {
        "rows": len(frame),
        "frauds": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "from": str(frame[time].min()),
        "to": str(frame[time].max()),
        "period": period,
        "per_period": per_period,
        "amount_by_class": {
            int(k): {s: float(v) for s, v in row.items()} for k, row in by_class.iterrows()
        },
        "split": {
            name: {"rows": len(part), "frauds": int(part[target].sum())}
            for name, part in [
                ("train", train),
                ("calibration", split.calibration),
                ("test", split.test),
            ]
        },
        "train_mean_fraud_amount": float(train.loc[train[target] == 1, amount].mean()),
    }


def render(s: dict[str, Any]) -> str:
    lines = [
        "# EDA",
        "",
        f"{s['rows']} rows, {s['frauds']} frauds ({s['fraud_rate']:.3%}), {s['from']} .. {s['to']}.",
        "",
        "## Temporal split (same cuts as the model configs)",
        "",
        "| slice | rows | frauds | rate |",
        "|---|---|---|---|",
    ]
    for name, part in s["split"].items():
        rate = part["frauds"] / part["rows"] if part["rows"] else 0.0
        lines.append(f"| {name} | {part['rows']} | {part['frauds']} | {rate:.3%} |")
    lines += [
        "",
        f"Mean fraud amount on the training slice: {s['train_mean_fraud_amount']:.2f}"
        " (the cost of a missed fraud in the cost matrix).",
        "",
        "## Amount by class",
        "",
        "| class | count | mean | median | p95 | max |",
        "|---|---|---|---|---|---|",
    ]
    for k, a in s["amount_by_class"].items():
        lines.append(
            f"| {k} | {a['count']:.0f} | {a['mean']:.2f} | {a['50%']:.2f} | {a['95%']:.2f} | {a['max']:.2f} |"
        )
    lines += [
        "",
        f"## Fraud per {s['period']}",
        "",
        "| start | rows | frauds | rate |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {p['start']} | {p['rows']} | {p['frauds']} | {p['rate']:.3%} |" for p in s["per_period"]
    ]
    return "\n".join(lines) + "\n"
