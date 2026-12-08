"""Replay a lead-time shock over the committed inventory benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from silkroad_lens.config import Config
from silkroad_lens.pipeline import build_inventory_metrics

PRESETS = (0, 1, 2, 3, 4)


def compare_corridor(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    config: Config,
    delay_weeks: int,
    service_level: float,
) -> pd.DataFrame:
    """Compare holding the current plan with updating it for a known delay."""
    if delay_weeks < 0:
        raise ValueError("Extra transit time must be nonnegative")
    if not 0.5 < service_level < 1:
        raise ValueError("Service-level setting must be between 50% and 100%")

    fixed, _ = build_inventory_metrics(
        predictions, panel, config, service_level=service_level, receipt_delay=delay_weeks
    )
    rows = fixed.assign(planning_delay_weeks=0, plan="Original lead time")
    if delay_weeks:
        adapted, _ = build_inventory_metrics(
            predictions,
            panel,
            config,
            service_level=service_level,
            planning_delay=delay_weeks,
            receipt_delay=delay_weeks,
        )
        rows = pd.concat(
            [rows, adapted.assign(planning_delay_weeks=delay_weeks, plan="Updated lead time")]
        )

    # Cost covers the replay windows. Average capital is a stock level, so average
    # the per-fold portfolio totals instead of adding the stocks across folds.
    keys = ["plan", "planning_delay_weeks", "policy"]
    by_fold = rows.groupby([*keys, "fold"], sort=False).agg(
        demand=("demand", "sum"),
        sales=("sales", "sum"),
        total_cost=("total_cost", "sum"),
        stockout_cost=("stockout_cost", "sum"),
        avg_on_hand=("avg_inventory_value", "sum"),
        avg_in_transit=("avg_in_transit_value", "sum"),
    )
    by_fold["fold_fill_rate"] = by_fold["sales"].div(by_fold["demand"].where(by_fold["demand"] > 0))
    comparison = (
        by_fold.groupby(level=keys, sort=False)
        .agg(
            demand=("demand", "sum"),
            sales=("sales", "sum"),
            total_cost=("total_cost", "sum"),
            stockout_cost=("stockout_cost", "sum"),
            avg_on_hand=("avg_on_hand", "mean"),
            avg_in_transit=("avg_in_transit", "mean"),
            worst_fold_fill_rate=("fold_fill_rate", "min"),
            fold_count=("demand", "size"),
        )
        .reset_index()
    )
    comparison["fill_rate"] = comparison["sales"].div(
        comparison["demand"].where(comparison["demand"] > 0)
    )
    comparison["avg_committed_capital"] = comparison["avg_on_hand"] + comparison["avg_in_transit"]
    comparison.insert(0, "receipt_delay_weeks", delay_weeks)
    comparison.insert(1, "service_setting", service_level)
    return comparison


def choose_policy(comparison: pd.DataFrame, fill_floor: float) -> pd.Series | None:
    """Choose the least-cost policy that met the requested fill floor in every fold."""
    feasible = comparison[comparison["worst_fold_fill_rate"] >= fill_floor]
    if feasible.empty:
        return None
    ordered = feasible.sort_values(["total_cost", "avg_committed_capital"], kind="stable")
    return ordered.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = Config.load(args.config)
    panel = pd.read_parquet(config.processed_data_path)
    predictions = pd.read_parquet(config.reports_dir / "backtest_predictions.parquet")
    grid = pd.concat(
        [
            compare_corridor(predictions, panel, config, delay, config.inventory.service_level)
            for delay in PRESETS
        ],
        ignore_index=True,
    )
    output = args.output or config.reports_dir / "corridor_sensitivity.csv"
    grid.to_csv(output, index=False, float_format="%.10g", lineterminator="\n")
    print(f"Wrote {len(grid)} policy comparisons to {output}")


if __name__ == "__main__":
    main()
