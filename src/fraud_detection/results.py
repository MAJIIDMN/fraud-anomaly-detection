"""Results tables for the README, built from the metrics that `tabkit eval` writes."""

from __future__ import annotations

import re
from typing import Any

Run = dict[str, Any]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def model_table(runs: list[Run]) -> str:
    """One row per run: PR-AUC with its 95% interval, ROC-AUC, recall at 1% FPR, precision@N, costs."""
    rows = []
    for r in runs:
        t, cal = r["test"], r["test"]["scores"]["calibrated"]
        lo, hi = t["intervals"]["pr_auc"]
        rows.append(
            [
                r["name"],
                r["pipeline"]["model"]["impl"],
                r["pipeline"]["imbalance"]["impl"],
                f"{cal['pr_auc']:.3f} ({lo:.3f} to {hi:.3f})",
                f"{cal['roc_auc']:.3f}",
                f"{cal['recall_at_fpr@0.01']:.3f}",
                f"{t['capacity']['precision_at_n']:.3f}",
                f"{t['decision']['chosen']['total_cost']:.0f}",
                f"{t['decision']['raw_0_5']['total_cost']:.0f}",
            ]
        )
    cap = runs[0]["test"]["capacity"]
    header = [
        "run",
        "model",
        "imbalance",
        "PR-AUC (95% interval)",
        "ROC-AUC",
        "recall @ 1% FPR",
        f"precision@{cap['n']} per {cap['period']}",
        "cost (cost-optimal threshold)",
        "cost (0.5 on raw scores)",
    ]
    return _table(header, rows)


def threshold_table(run: Run) -> str:
    """Flags, misses, false alarms and cost at 0.5 against the cost-optimal threshold."""
    d = run["test"]["decision"]
    cut = re.search(r"threshold ([0-9.]+)", d["rule"])
    label = f"cost-optimal: {cut.group(1)}, chosen on the calibration slice" if cut else d["rule"]
    rows = [
        [name, *(f"{part[k]:.0f}" for k in ("flagged", "tp", "fn", "fp", "total_cost"))]
        for name, part in [("0.5 on raw scores", d["raw_0_5"]), (label, d["chosen"])]
    ]
    header = ["threshold", "flagged", "caught fraud", "missed fraud", "false alarms", "total cost"]
    base, chosen = d["raw_0_5"]["total_cost"], d["chosen"]["total_cost"]
    change = f"\nCost change versus 0.5: {(chosen - base) / base:+.1%}.\n" if base else ""
    return _table(header, rows) + change


def calibration_table(runs: list[Run]) -> str:
    """Brier, ECE and log loss before (raw) and after calibration."""
    rows = []
    for r in runs:
        raw, cal = r["test"]["scores"]["raw"], r["test"]["scores"]["calibrated"]
        cells = [f"{s[k]:.4f}" for k in ("brier", "ece", "log_loss") for s in (raw, cal)]
        rows.append([r["name"], *cells])
    header = [
        "run",
        "Brier raw",
        "Brier cal.",
        "ECE raw",
        "ECE cal.",
        "log loss raw",
        "log loss cal.",
    ]
    return _table(header, rows)


def stability_table(runs: list[Run]) -> str:
    """PR-AUC per period on the test slice, one column per run."""
    periods = [p["period"] for p in runs[0]["test"]["per_period"]]
    rows = []
    for i, period in enumerate(periods):
        part = runs[0]["test"]["per_period"][i]
        cells = []
        for r in runs:
            value = r["test"]["per_period"][i]["pr_auc"]
            cells.append("n/a" if value is None else f"{value:.3f}")
        rows.append([period, str(part["rows"]), str(part["positives"]), *cells])
    return _table(["period start", "rows", "frauds", *(r["name"] for r in runs)], rows)


def render(runs: list[Run], main: str) -> str:
    chosen = next(r for r in runs if r["name"] == main)
    return "\n".join(
        [
            "# Results on the ULB temporal test slice",
            "",
            "## Models",
            "",
            model_table(runs),
            f"## Threshold ({main})",
            "",
            threshold_table(chosen),
            "## Calibration",
            "",
            calibration_table(runs),
            "## Stability (PR-AUC per period)",
            "",
            stability_table(runs),
        ]
    )
