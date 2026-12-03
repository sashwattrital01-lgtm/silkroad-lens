"""Inventory simulation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silkroad_lens.optimization.inventory import (
    aggregate_inventory,
    sigma_from_interval,
    simulate_inventory,
)


def test_sigma_from_interval() -> None:
    sigma = sigma_from_interval(np.array([0.0]), np.array([10.0]), coverage=0.8)
    assert np.isclose(sigma[0], 10.0 / (2 * 1.2815515655446004))


def test_no_stockout_when_inventory_is_ample() -> None:
    result = simulate_inventory(
        demand=np.full(8, 10.0),
        forecast_mean=np.full(8, 10.0),
        forecast_sigma=np.zeros(8),
        unit_price=10.0,
        lead_time=2,
        policy="newsvendor",
        initial_inventory=500.0,
    )
    assert result.fill_rate == 1.0
    assert result.stockout_units == 0.0
    assert result.orders == 0


def test_stockout_when_initial_inventory_is_zero() -> None:
    result = simulate_inventory(
        demand=np.full(8, 10.0),
        forecast_mean=np.full(8, 10.0),
        forecast_sigma=np.zeros(8),
        unit_price=10.0,
        lead_time=3,
        policy="newsvendor",
        service_level=0.95,
        initial_inventory=0.0,
    )
    assert result.fill_rate < 1.0
    assert result.stockout_units > 0.0
    assert result.stockout_cost > 0.0


def test_simulation_rejects_mismatched_lengths() -> None:
    try:
        simulate_inventory(
            demand=[1.0, 2.0],
            forecast_mean=[1.0],
            forecast_sigma=[0.0],
            unit_price=1.0,
            lead_time=1,
        )
    except ValueError as error:
        assert "equal length" in str(error)
    else:
        raise AssertionError("Expected a ValueError")


def test_aggregate_inventory_computes_deltas() -> None:
    frame = pd.DataFrame(
        {
            "policy": [
                "Status quo: seasonal naive + cover",
                "SilkRoad Lens: quantile forecast + 99% newsvendor",
            ],
            "demand": [100, 100],
            "sales": [90, 95],
            "avg_inventory_value": [1000, 700],
            "stockout_units": [10, 5],
            "stockout_cost": [100, 50],
            "holding_cost": [40, 30],
            "order_cost": [10, 10],
            "total_cost": [150, 90],
            "orders": [2, 2],
        }
    )
    aggregate = aggregate_inventory(frame).set_index("policy")
    model = aggregate.loc["SilkRoad Lens: quantile forecast + 99% newsvendor"]
    assert model["fill_rate"] == 0.95
    assert model["cash_released_vs_baseline"] == 300
    assert model["cost_savings_vs_baseline"] == 60
