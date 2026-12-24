"""Tests run on the small synthetic sample client, so they need no download and take seconds.
The environment is pointed at a temporary warehouse BEFORE revcast is imported."""

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="revcast-test-"))
os.environ["REVCAST_DATA_DIR"] = str(_TMP)
os.environ["REVCAST_WAREHOUSE"] = str(_TMP / "warehouse.duckdb")
os.environ["REVCAST_MLFLOW_DIR"] = str(_TMP / "mlflow")
os.environ.pop("GOOGLE_API_KEY", None)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "clients" / "sample_shop.yaml"


@pytest.fixture(scope="session")
def sample_cfg():
    from revcast.config import load_client

    return load_client(SAMPLE)


@pytest.fixture(scope="session")
def warehouse(sample_cfg):
    from revcast.config import WAREHOUSE
    from revcast.ingest import ingest
    from revcast.warehouse import build

    build(sample_cfg, ingest(sample_cfg), WAREHOUSE)
    return WAREHOUSE
