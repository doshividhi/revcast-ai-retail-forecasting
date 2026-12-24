"""Project paths and the per-client dataset config (a YAML file in clients/)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("REVCAST_DATA_DIR", ROOT / "data"))
WAREHOUSE = Path(os.getenv("REVCAST_WAREHOUSE", DATA_DIR / "warehouse.duckdb"))
MLRUNS = Path(os.getenv("REVCAST_MLRUNS", ROOT / "mlruns"))
REPORTS = ROOT / "reports"
DEFAULT_CLIENT = ROOT / "clients" / "uk_online_retail.yaml"

CANONICAL = ["invoice", "sku", "description", "quantity", "timestamp", "unit_price", "customer", "country"]


class Source(BaseModel):
    path: str
    format: str = Field(pattern="^(parquet|csv)$")


class Rules(BaseModel):
    currency: str = "GBP"
    cancellation_prefix: str = "C"
    product_sku_regex: str = ".*"
    closed_weekdays: list[int] = []


class ClientConfig(BaseModel):
    name: str
    description: str = ""
    source: Source
    columns: dict[str, str]
    rules: Rules = Rules()

    def check(self) -> None:
        missing = [c for c in CANONICAL if c not in self.columns]
        if missing:
            raise ValueError(f"{self.name}: config is missing column mappings for {missing}")

    def source_path(self) -> Path:
        p = Path(self.source.path)
        return p if p.is_absolute() else ROOT / p


def load_client(path: str | Path = DEFAULT_CLIENT) -> ClientConfig:
    cfg = ClientConfig(**yaml.safe_load(Path(path).read_text()))
    cfg.check()
    return cfg
