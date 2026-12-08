"""Regressions for common starting stock, physical arrivals and policy choice."""

from pathlib import Path

import pandas as pd
import pytest

from silkroad_lens.config import Config
from silkroad_lens.optimization.corridor import choose_policy, compare_corridor
from silkroad_lens.optimization.inventory import simulate_inventory


def test_planning_time_does_not_change_physical_receipt_time() -> None:
    shared = {
        "demand": [10.0] * 4,
        "forecast_mean": [10.0] * 4,
        "forecast_sigma": [0.0] * 4,
        "unit_price": 10.0,
        "initial_inventory": 10.0,
        "receipt_lead_time": 3,
        "include_open_orders": True,
        "policy": "baseline",
    }
    fixed = simulate_inventory(**shared, lead_time=1)
    adapted = simulate_inventory(**shared, lead_time=3)
    assert fixed.initial_inventory == adapted.initial_inventory == 10
    assert fixed.stockout_units == adapted.stockout_units == 20
    assert adapted.avg_in_transit > fixed.avg_in_transit > 0


def test_committed_corridor_case_replays_and_respects_fill_constraint() -> None:
    root = Path(__file__).resolve().parents[1]
    config = Config.load(root / "configs/base.yaml")
    snapshot = pd.read_csv(root / "reports/corridor_sensitivity.csv")
    actual = compare_corridor(
        pd.read_parquet(config.reports_dir / "backtest_predictions.parquet"),
        pd.read_parquet(config.processed_data_path),
        config,
        delay_weeks=2,
        service_level=0.99,
    )
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        snapshot[snapshot["receipt_delay_weeks"].eq(2)].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-8,
    )
    assert actual["demand"].nunique() == 1
    assert choose_policy(actual, 0.85) is None
    best = choose_policy(actual, 0.78)
    assert best is not None
    assert best["plan"] == "Updated lead time"
    assert best["worst_fold_fill_rate"] >= 0.78
    assert best["avg_committed_capital"] == pytest.approx(
        best["avg_on_hand"] + best["avg_in_transit"]
    )
