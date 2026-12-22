# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

.PHONY: setup hooks test lint format synth-eval clean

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

synth-eval:       ## HGB without vs with per-card velocity features on tabkit's synthetic transactions
	$(RUN) tabkit eval -c configs/synth-hgb.yaml --out-dir runs/synth

clean:            ## remove run outputs (keeps downloaded data)
	rm -rf runs
