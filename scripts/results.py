"""Build runs/results.md and docs/images/reliability.png from the runs `make eval` wrote."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from tabkit.plots import write_plots

from fraud_detection.results import render, write_shapley_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("runs/eval/summary.json"))
    parser.add_argument("--main", default="ulb-hgb", help="Run for the threshold table and figure.")
    parser.add_argument("--title", default="Results on the ULB temporal test slice")
    parser.add_argument("--out", type=Path, default=Path("runs/results.md"))
    parser.add_argument("--images", type=Path, default=Path("docs/images"))
    args = parser.parse_args()

    runs = json.loads(args.summary.read_text())
    text = render(runs, args.main, args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)

    main_run = next(r for r in runs if r["name"] == args.main)
    args.images.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        written = {p.name: p for p in write_plots(main_run, Path(tmp))}
        shutil.copy(written["reliability.png"], args.images / "reliability.png")
    if write_shapley_figure(main_run, args.images / "shap_example.png"):
        print(f"wrote {args.images / 'shap_example.png'}")
    print(text, end="")
    print(f"wrote {args.out} and {args.images / 'reliability.png'}")


if __name__ == "__main__":
    main()
