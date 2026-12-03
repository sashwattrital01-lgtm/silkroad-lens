"""Tests for panel construction and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from silkroad_lens.data.load import build_weekly_panel, clean_transactions
from silkroad_lens.data.synthetic import generate_synthetic_panel
from silkroad_lens.data.validate import validate_panel


def test_synthetic_panel_is_valid() -> None:
    panel = generate_synthetic_panel(n_skus=4, n_weeks=30, seed=11)
    validate_panel(panel, min_weeks=20)
    assert panel["sku"].nunique() == 4
    assert panel["week"].nunique() == 30
    assert (panel["demand"] >= 0).all()
    assert panel.duplicated(["sku", "week"]).sum() == 0


def test_validate_rejects_negative_demand() -> None:
    panel = generate_synthetic_panel(n_skus=2, n_weeks=20, seed=3)
    panel.loc[0, "demand"] = -1
    with pytest.raises(ValueError, match="negative demand"):
        validate_panel(panel)


def test_validate_rejects_duplicate_sku_week() -> None:
    panel = generate_synthetic_panel(n_skus=2, n_weeks=20, seed=3)
    duplicated = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel(duplicated)


def test_week_bucket_starts_on_monday() -> None:
    """Sunday transactions must fall into the Monday-starting bucket."""
    transactions = pd.DataFrame(
        {
            "Invoice": ["10001", "10002"],
            "StockCode": ["12345", "12345"],
            "Description": ["Test product", "Test product"],
            "Quantity": [3, 4],
            "InvoiceDate": pd.to_datetime(["2024-01-01 10:00", "2024-01-07 18:00"]),
            "Price": [2.0, 2.0],
        }
    )
    cleaned = clean_transactions(transactions)
    assert cleaned["week"].nunique() == 1
    assert cleaned["week"].iloc[0] == pd.Timestamp("2024-01-01")

    panel = build_weekly_panel(
        cleaned, top_n=1, min_weeks=1, min_total_demand=1, lead_time_weeks=4
    )
    assert len(panel) == 1
    assert panel.loc[0, "demand"] == 7
    assert panel.loc[0, "week"] == pd.Timestamp("2024-01-01")


def test_clean_transactions_drops_returns_and_non_products() -> None:
    transactions = pd.DataFrame(
        {
            "Invoice": ["10001", "C10002", "10003", "10004"],
            "StockCode": ["12345", "12346", "POST", "12347"],
            "Description": ["Keep", "Return", "Postage", "Keep 2"],
            "Quantity": [2, -2, 1, 0],
            "InvoiceDate": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"]
            ),
            "Price": [3.0, 3.0, 1.0, 4.0],
        }
    )
    cleaned = clean_transactions(transactions)
    assert cleaned["StockCode"].tolist() == ["12345"]
    assert cleaned["Quantity"].sum() == 2
