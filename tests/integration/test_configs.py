from pathlib import Path

import pytest
from tabkit.config import load_config
from tabkit.pipeline import run

CONFIGS = sorted(Path("configs").glob("*.yaml"))
PIPELINES = [p for p in CONFIGS if "candidates" not in p.read_text()]
SAMPLE = {"impl": "ulb_sample", "n_rows": 4000, "fraud_rate": 0.03}


def small(path: Path):
    """The config as committed, on a small offline dataset, without the slow extras."""
    config = load_config(path)
    data = SAMPLE if config.dataset.impl == "ulb_creditcard" else {"n_rows": 3000}
    overrides = {"dataset": data, "evaluation": {"bootstrap": 0}}
    return load_config(path, overrides)


@pytest.mark.parametrize("path", PIPELINES, ids=lambda p: p.stem)
def test_every_pipeline_config_runs_end_to_end_on_a_small_dataset(path):
    config = small(path)
    if config.model.impl in {"lightgbm", "xgboost", "catboost"}:
        pytest.importorskip(config.model.impl)
    assert "fraud_detection.stages" in config.plugins

    metrics = run(config).metrics

    test = metrics["test"]
    assert 0 < test["scores"]["calibrated"]["pr_auc"] <= 1
    assert test["decision"]["chosen"]["total_cost"] >= 0
    assert test["per_period"]


def test_ulb_bench_ranks_every_candidate_on_the_sample():
    from tabkit.bench import load_bench, run_bench

    spec = load_bench("configs/bench-ulb.yaml", {"dataset": SAMPLE, "cv": {"folds": 2}})
    result = run_bench(spec)

    names = [row["name"] for row in result["ranking"]]
    assert sorted(names) == sorted(c.name for c in spec.candidates)
