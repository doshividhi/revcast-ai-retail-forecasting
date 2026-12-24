import pandas as pd
import pytest

from revcast.ingest import DataContractError, read_raw, to_canonical


def test_maps_client_columns_to_canonical(sample_cfg):
    df = to_canonical(read_raw(sample_cfg), sample_cfg)
    assert list(df.columns) == [
        "invoice",
        "sku",
        "description",
        "quantity",
        "timestamp",
        "unit_price",
        "customer",
        "country",
    ]
    assert df["quantity"].dtype == "float64"
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_missing_column_is_rejected(sample_cfg):
    raw = read_raw(sample_cfg).drop(columns=["qty"])
    with pytest.raises(DataContractError, match="columns not found"):
        to_canonical(raw, sample_cfg)


def test_bad_number_is_rejected(sample_cfg):
    raw = read_raw(sample_cfg)
    raw.loc[0, "price_each"] = "twelve"
    with pytest.raises(DataContractError, match="invalid values"):
        to_canonical(raw, sample_cfg)


def test_empty_required_value_is_rejected(sample_cfg):
    raw = read_raw(sample_cfg)
    raw.loc[3, "product_code"] = None
    with pytest.raises(DataContractError, match="empty values"):
        to_canonical(raw, sample_cfg)


def test_float_customer_ids_become_text(sample_cfg):
    raw = read_raw(sample_cfg)
    raw["customer_ref"] = "13085.0"
    assert to_canonical(raw, sample_cfg)["customer"].iloc[0] == "13085"
