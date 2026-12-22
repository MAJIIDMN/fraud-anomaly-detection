from fraud_detection.results import calibration_table, model_table, threshold_table


def run(name="ulb-hgb", pr_auc=0.7746):
    def decision(flagged, tp, fp, fn, cost):
        return {"flagged": flagged, "tp": tp, "fp": fp, "fn": fn, "total_cost": cost}

    return {
        "name": name,
        "pipeline": {"model": {"impl": "hgb"}, "imbalance": {"impl": "class_weight"}},
        "test": {
            "scores": {
                "raw": {"pr_auc": 0.77, "brier": 0.0064, "ece": 0.07, "log_loss": 0.17},
                "calibrated": {
                    "pr_auc": pr_auc,
                    "roc_auc": 0.9717,
                    "recall_at_fpr@0.01": 0.8511,
                    "brier": 0.0004,
                    "ece": 0.0002,
                    "log_loss": 0.0028,
                },
            },
            "intervals": {"pr_auc": [0.68, 0.85]},
            "capacity": {"n": 10, "period": "1h", "precision_at_n": 0.63},
            "decision": {
                "rule": "cost-minimising threshold 0.0271 (fn=112, fp=5, tp=5)",
                "chosen": decision(131, 73, 58, 21, 3007.0),
                "raw_0_5": decision(96, 70, 26, 24, 3168.0),
            },
        },
    }


def test_model_table_has_one_row_per_run_with_interval_and_costs():
    text = model_table([run(), run("ulb-logreg", 0.7821)])

    assert (
        "| ulb-hgb | hgb | class_weight | 0.775 (0.680 to 0.850) | 0.972 | 0.851 | 0.630 | 3007 | 3168 |"
        in text
    )
    assert text.count("\n| ulb-") == 2


def test_threshold_table_compares_the_default_with_the_cost_optimal_cut():
    text = threshold_table(run())

    assert "| 0.5 on raw scores | 96 | 70 | 24 | 26 | 3168 |" in text
    assert (
        "| cost-optimal: 0.0271, chosen on the calibration slice | 131 | 73 | 21 | 58 | 3007 |"
        in text
    )
    assert "-5.1%" in text


def test_calibration_table_shows_raw_and_calibrated_scores():
    assert "| ulb-hgb | 0.0064 | 0.0004 | 0.0700 | 0.0002 | 0.1700 | 0.0028 |" in calibration_table(
        [run()]
    )


def test_shapley_figure_is_written_only_when_the_run_has_per_row_values(tmp_path):
    from fraud_detection.results import write_shapley_figure

    explained = run()
    explained["explain"] = {
        "rows": [{"row": 7, "score": 0.9, "base": -6.0, "all": {"V14": 2.5, "V4": 1.0, "V2": -0.3}}]
    }

    assert write_shapley_figure(explained, tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 0
    assert not write_shapley_figure(run(), tmp_path / "b.png")
