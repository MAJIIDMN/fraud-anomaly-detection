# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

.PHONY: setup hooks test lint format data eda train eval bench results smoke synth-eval clean

setup:            ## project + tabkit (parquet, plots) + dev tools
	uv sync

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

format:
	$(RUN) ruff check --fix src tests scripts
	$(RUN) ruff format src tests scripts

data: data/raw/creditcard.parquet  ## download ULB credit card fraud (OpenML 1597, 73 MB)

data/raw/creditcard.parquet:
	$(RUN) python scripts/download_data.py

eda: data          ## class balance, temporal split and fraud per 6h on ULB -> runs/eda/eda.md
	$(RUN) python scripts/eda.py

CONFIG ?= configs/ulb-logreg.yaml
EVAL_CONFIGS := $(addprefix configs/,ulb-logreg.yaml ulb-hgb-none.yaml ulb-hgb.yaml ulb-hgb-undersample.yaml ulb-hgb-smote.yaml ulb-hgb-context.yaml ulb-iforest.yaml ulb-autoencoder.yaml)

train: data       ## fit CONFIG on ULB and write runs/<name>/vN/
	$(RUN) tabkit train -c $(CONFIG)

eval: data        ## every ULB config on the same temporal holdout -> runs/eval/report.md
	$(RUN) tabkit eval $(addprefix -c ,$(EVAL_CONFIGS)) --out-dir runs/eval

bench: data       ## rank six candidates over 3 rolling-origin folds on ULB -> runs/bench/report.md
	$(RUN) tabkit bench -c configs/bench-ulb.yaml

MAIN ?= ulb-hgb

results:          ## README tables from runs/eval -> runs/results.md, docs/images/reliability.png
	$(RUN) python scripts/results.py --main $(MAIN)

SMOKE_CONFIGS := configs/ulb-logreg.yaml configs/ulb-hgb-smote.yaml configs/ulb-iforest.yaml

smoke:            ## offline: three ULB configs on the seeded ULB-shaped sample (no download)
	$(RUN) tabkit eval $(addprefix -c ,$(SMOKE_CONFIGS)) -o dataset.impl=ulb_sample -o evaluation.bootstrap=50 --out-dir runs/smoke

synth-eval:       ## HGB without vs with per-card velocity features on tabkit's synthetic transactions
	$(RUN) tabkit eval -c configs/synth-hgb.yaml -c configs/synth-hgb-velocity.yaml --out-dir runs/synth
	$(RUN) python scripts/results.py --summary runs/synth/summary.json --main synth-hgb-velocity --out runs/synth/results.md --images runs/synth/images --title "Results on tabkit's synthetic card transactions"

clean:            ## remove run outputs (keeps downloaded data)
	rm -rf runs
