"""Download the ULB credit card fraud data (OpenML id 1597) into data/raw/creditcard.parquet."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
EXPECTED_ROWS = 284_807


def download(url: str, out: Path) -> str:
    """Stream URL to OUT through a temporary file; return the file's sha256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as fh:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            fh.write(chunk)
    partial.replace(out)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/creditcard.parquet"))
    parser.add_argument("--url", default=URL)
    parser.add_argument("--force", action="store_true", help="Download even if the file exists.")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        print(f"{args.out} exists; use --force to download again")
    else:
        sha = download(args.url, args.out)
        print(f"downloaded {args.url} -> {args.out} (sha256 {sha})")

    import pyarrow.parquet as pq

    rows = pq.ParquetFile(args.out).metadata.num_rows
    if rows != EXPECTED_ROWS:
        print(f"expected {EXPECTED_ROWS} rows, found {rows}", file=sys.stderr)
        return 1
    print(f"{args.out}: {rows} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
