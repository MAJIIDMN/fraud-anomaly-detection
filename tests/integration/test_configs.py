from pathlib import Path

import pytest
from tabkit.config import load_config
from tabkit.pipeline import run

CONFIGS = sorted(Path("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_config_loads_with_the_project_plugins(path):
    config = load_config(path)
    assert "fraud_detection.stages" in config.plugins


def test_synthetic_config_runs_end_to_end():
    config = load_config(
        "configs/synth-hgb.yaml",
        {"dataset": {"n_rows": 3000}, "evaluation": {"bootstrap": 0}, "explain": {"impl": "none"}},
    )
    metrics = run(config).metrics
    assert metrics["data"]["rows"] == 3000
    assert 0 < metrics["test"]["scores"]["calibrated"]["pr_auc"] <= 1
