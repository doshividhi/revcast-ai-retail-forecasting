"""Read a client's sales export, map it to the canonical schema, and check it.

Canonical schema (one row per invoice line):
    invoice str, sku str, description str, quantity float, timestamp datetime,
    unit_price float, customer str (nullable), country str
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CANONICAL, DATA_DIR, ClientConfig

REQUIRED = ["invoice", "sku", "quantity", "timestamp", "unit_price"]


class DataContractError(ValueError):
    pass


def read_raw(cfg: ClientConfig) -> pd.DataFrame:
    path = cfg.source_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. For the default dataset run: python scripts/get_data.py")
    return pd.read_parquet(path) if cfg.source.format == "parquet" else pd.read_csv(path, dtype=str)


def to_canonical(raw: pd.DataFrame, cfg: ClientConfig) -> pd.DataFrame:
    missing = [src for src in cfg.columns.values() if src not in raw.columns]
    if missing:
        raise DataContractError(f"columns not found in the file: {missing}")
    df = raw[[cfg.columns[c] for c in CANONICAL]].copy()
    df.columns = CANONICAL
    try:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="raise").astype("float64")
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="raise").astype("float64")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataContractError(f"a numeric or date column has invalid values: {exc}") from exc
    for col in ("invoice", "sku", "description", "country", "customer"):
        df[col] = df[col].astype("string").str.strip()
    # Customer ids often arrive as floats (13085.0): store them as clean text.
    df["customer"] = df["customer"].str.replace(r"\.0$", "", regex=True)
    nulls = {c: int(df[c].isna().sum()) for c in REQUIRED if df[c].isna().any()}
    if nulls:
        raise DataContractError(f"required columns have empty values: {nulls}")
    return df


def ingest(cfg: ClientConfig, out_dir: Path | None = None) -> Path:
    df = to_canonical(read_raw(cfg), cfg)
    out = (out_dir or DATA_DIR / "staged") / f"{cfg.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out
