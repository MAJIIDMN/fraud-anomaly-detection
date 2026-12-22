"""Write runs/eda/eda.md and eda.json for the ULB data (or the offline sample with --sample)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabkit.core.registry import DATASETS

import fraud_detection.stages  # noqa: F401
from fraud_detection.eda import render, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use the ULB-shaped sample.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eda"))
    parser.add_argument("--period", default="6h")
    args = parser.parse_args()

    impl = "ulb_sample" if args.sample else "ulb_creditcard"
    summary = summarize(DATASETS.create({"impl": impl}).load(), period=args.period)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = render(summary)
    (args.out_dir / "eda.md").write_text(text)
    (args.out_dir / "eda.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(text, end="")
    print(f"wrote {args.out_dir / 'eda.md'}")


if __name__ == "__main__":
    main()
