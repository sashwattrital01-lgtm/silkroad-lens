"""Newsvendor and periodic-review inventory simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class InventoryResult:
    fill_rate: float
    avg_inventory: float
    stockout_units: float
    stockout_cost: float
    holding_cost: float
    order_cost: float
    total_cost: float
    orders: int
    initial_inventory: float
    avg_in_transit: float = 0.0


def sigma_from_interval(
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
    coverage: float = 0.8,
) -> np.ndarray:
    """Approximate a demand standard deviation from an 80% interval."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    z = float(norm.ppf(0.5 + coverage / 2))
    return np.maximum(0.0, (upper - lower) / (2 * z))


def simulate_inventory(
    demand: np.ndarray | list[float],
    forecast_mean: np.ndarray | list[float],
    forecast_sigma: np.ndarray | list[float],
    unit_price: float,
    lead_time: int,
    policy: str = "newsvendor",
    gross_margin: float = 0.4,
    holding_cost_rate: float = 0.20,
    order_cost: float = 50.0,
    service_level: float = 0.95,
    review_period: int = 1,
    initial_inventory: float | None = None,
    *,
    receipt_lead_time: int | None = None,
    include_open_orders: bool = False,
) -> InventoryResult:
    """Simulate a weekly (s, S) policy against realized demand.

    Policies:
    - ``baseline``: order up to a fixed cover of the forecast, no safety stock.
    - ``newsvendor``: order up to lead-time demand plus a service-level buffer.

    Receipt lead time controls physical arrivals independently of the time the
    planner uses. Include open orders to simulate a planner that keeps operating
    at the evaluation cutoff and pays ordering costs when orders are placed.
    """
    demand = np.maximum(0.0, np.asarray(demand, dtype=float))
    forecast_mean = np.maximum(0.0, np.asarray(forecast_mean, dtype=float))
    forecast_sigma = np.maximum(0.0, np.asarray(forecast_sigma, dtype=float))
    if not (len(demand) == len(forecast_mean) == len(forecast_sigma)):
        raise ValueError("demand, forecast_mean, and forecast_sigma must have equal length")
    if policy not in {"baseline", "newsvendor"}:
        raise ValueError("policy must be 'baseline' or 'newsvendor'")

    n = len(demand)
    lead_time = max(0, int(lead_time))
    arrival_lag = lead_time if receipt_lead_time is None else receipt_lead_time
    if arrival_lag < 0:
        raise ValueError("Receipt lead time must be nonnegative")
    review_period = max(1, int(review_period))
    # Continue the final forecast through the protection period at the test boundary.
    if include_open_orders and n:
        extension = lead_time + review_period
        forecast_mean = np.pad(forecast_mean, (0, extension), mode="edge")
        forecast_sigma = np.pad(forecast_sigma, (0, extension), mode="edge")
    unit_cost = float(unit_price) * (1.0 - gross_margin)
    unit_margin = float(unit_price) * gross_margin
    holding_per_unit_week = unit_cost * holding_cost_rate / 52.0

    if initial_inventory is None:
        initial_inventory = float(np.mean(demand[: min(4, n)]) * lead_time) if n else 0.0
    inventory = float(max(0.0, initial_inventory))

    pipeline: dict[int, float] = {}
    total_demand = 0.0
    total_sales = 0.0
    inventory_sum = 0.0
    in_transit_sum = 0.0
    stockout_units = 0.0
    stockout_cost = 0.0
    holding_cost_total = 0.0
    order_cost_total = 0.0
    orders = 0

    for t in range(n):
        inventory += pipeline.pop(t, 0.0)
        demand_t = demand[t]
        sales = min(inventory, demand_t)
        lost = demand_t - sales
        inventory -= sales

        total_demand += demand_t
        total_sales += sales
        stockout_units += lost
        stockout_cost += lost * unit_margin

        position = inventory + sum(pipeline.values())
        if policy == "baseline":
            reorder_point = forecast_mean[t] * lead_time
            target = forecast_mean[t] * (lead_time + review_period)
        else:
            end = t + max(1, lead_time)
            lead_mean = float(np.sum(forecast_mean[t:end]))
            lead_sigma = float(np.sqrt(np.sum(forecast_sigma[t:end] ** 2)))
            z = float(norm.ppf(service_level))
            reorder_point = lead_mean + z * lead_sigma
            target = reorder_point + float(np.sum(forecast_mean[t : t + review_period]))

        if position <= reorder_point and target > position:
            arrival = t + arrival_lag
            if arrival < n or include_open_orders:
                quantity = target - position
                if arrival_lag == 0:
                    inventory += quantity
                else:
                    pipeline[arrival] = pipeline.get(arrival, 0.0) + quantity
                order_cost_total += order_cost
                orders += 1
        in_transit_sum += sum(pipeline.values())
        holding_cost_total += inventory * holding_per_unit_week
        inventory_sum += inventory

    avg_inventory = inventory_sum / n if n else 0.0
    fill_rate = total_sales / total_demand if total_demand > 0 else float("nan")
    total_cost = stockout_cost + holding_cost_total + order_cost_total
    return InventoryResult(
        fill_rate=float(fill_rate),
        avg_inventory=float(avg_inventory),
        stockout_units=float(stockout_units),
        stockout_cost=float(stockout_cost),
        holding_cost=float(holding_cost_total),
        order_cost=float(order_cost_total),
        total_cost=float(total_cost),
        orders=int(orders),
        initial_inventory=float(initial_inventory),
        avg_in_transit=in_transit_sum / n if n else 0.0,
    )


def aggregate_inventory(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SKU-level simulation rows into policy-level metrics."""
    grouped = results.groupby("policy", sort=False).agg(
        total_demand=("demand", "sum"),
        total_sales=("sales", "sum"),
        avg_inventory_value=("avg_inventory_value", "sum"),
        stockout_units=("stockout_units", "sum"),
        stockout_cost=("stockout_cost", "sum"),
        holding_cost=("holding_cost", "sum"),
        order_cost=("order_cost", "sum"),
        total_cost=("total_cost", "sum"),
        orders=("orders", "sum"),
    )
    grouped["fill_rate"] = grouped["total_sales"] / grouped["total_demand"].replace(0, np.nan)

    baseline_policy = "Status quo: seasonal naive + cover"
    if baseline_policy in grouped.index:
        grouped["cash_released_vs_baseline"] = (
            grouped.loc[baseline_policy, "avg_inventory_value"]
            - grouped["avg_inventory_value"]
        )
        grouped["cost_savings_vs_baseline"] = (
            grouped.loc[baseline_policy, "total_cost"] - grouped["total_cost"]
        )
    else:
        grouped["cash_released_vs_baseline"] = np.nan
        grouped["cost_savings_vs_baseline"] = np.nan

    return grouped.reset_index()
