# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

.PHONY: setup hooks test lint format data eda synth-eval clean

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

synth-eval:       ## HGB without vs with per-card velocity features on tabkit's synthetic transactions
	$(RUN) tabkit eval -c configs/synth-hgb.yaml --out-dir runs/synth

clean:            ## remove run outputs (keeps downloaded data)
	rm -rf runs
