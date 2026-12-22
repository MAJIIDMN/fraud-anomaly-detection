import importlib.util
from pathlib import Path

import pytest
from pyarrow.lib import ArrowInvalid

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def test_broken_download_leaves_no_file(tmp_path):
    source = tmp_path / "not-parquet.bin"
    source.write_bytes(b"truncated bytes")
    out = tmp_path / "raw" / "creditcard.parquet"

    with pytest.raises(ArrowInvalid):
        download_data.download(source.as_uri(), out)

    assert not out.exists()
    assert not out.with_suffix(".parquet.part").exists()
