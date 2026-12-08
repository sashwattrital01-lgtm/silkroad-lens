"""End-to-end pipeline: data -> forecast -> inventory -> reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Config
from .data.load import load_or_build_panel
from .data.validate import validate_panel
from .explain.briefing import write_brief
from .features.build import compute_sku_stats
from .models.baselines import baseline_forecasts
from .models.forecaster import GlobalForecaster
from .models.metrics import sku_metrics, summarize_predictions
from .optimization.inventory import (
    aggregate_inventory,
    sigma_from_interval,
    simulate_inventory,
)


def _format_service_level(value: float) -> str:
    """Format a service level without rounding 97.5% to 98% or 99.5% to 100%."""
    percent = float(value) * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def backtest_panel(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Rolling-origin backtest with recursive forecasts for every model."""
    max_week = panel["week"].max()
    horizon = config.forecast.horizon
    folds = config.forecast.folds
    frames = []

    for fold in range(folds):
        cutoff = max_week - pd.Timedelta(weeks=(folds - fold) * horizon)
        train = panel[panel["week"] <= cutoff].copy()
        valid = panel[
            (panel["week"] > cutoff)
            & (panel["week"] <= cutoff + pd.Timedelta(weeks=horizon))
        ].copy()
        if train["week"].nunique() < 20 or valid.empty:
            continue

        stats = compute_sku_stats(train)
        valid = valid[valid["sku"].isin(stats.index)].copy()
        forecaster = GlobalForecaster(
            quantiles=config.forecast.quantiles,
            lags=config.model.lags,
            rolls=config.model.rolls,
            random_state=config.model.random_state,
            max_iter=config.model.max_iter,
            learning_rate=config.model.learning_rate,
            max_leaf_nodes=config.model.max_leaf_nodes,
            min_samples_leaf=config.model.min_samples_leaf,
        ).fit(
            train,
            stats=stats,
            calibration_weeks=config.forecast.calibration_weeks,
        )

        for sku, valid_sku in valid.groupby("sku", sort=False):
            valid_sku = valid_sku.sort_values("week")
            history = (
                train[train["sku"] == sku]
                .sort_values("week")["demand"]
                .to_numpy(dtype=float)
            )
            if len(history) < 8 or len(valid_sku) == 0:
                continue

            actual = valid_sku["demand"].to_numpy(dtype=float)
            weeks = valid_sku["week"].to_numpy()
            promo = valid_sku["promo"].to_numpy(dtype=float)
            stats_row = stats.loc[sku]

            model_forecast = forecaster.predict(history, weeks, stats_row, promo=promo)
            baselines = baseline_forecasts(
                history,
                len(valid_sku),
                season=config.forecast.season_length,
            )

            candidates = {
                "Seasonal naive": baselines["Seasonal naive"],
                "Moving average": baselines["Moving average"],
                "Drift": baselines["Drift"],
                "Quantile GBM": {
                    "pred": model_forecast["pred"].to_numpy(dtype=float),
                    "p10": model_forecast["p10"].to_numpy(dtype=float),
                    "p90": model_forecast["p90"].to_numpy(dtype=float),
                },
            }

            for model_name, values in candidates.items():
                frames.append(
                    pd.DataFrame(
                        {
                            "model": model_name,
                            "fold": fold,
                            "cutoff": cutoff,
                            "sku": sku,
                            "week": weeks,
                            "actual": actual,
                            "pred": np.maximum(0.0, np.asarray(values["pred"], dtype=float)),
                            "p10": np.maximum(0.0, np.asarray(values["p10"], dtype=float)),
                            "p90": np.maximum(0.0, np.asarray(values["p90"], dtype=float)),
                        }
                    )
                )

    if not frames:
        raise RuntimeError("Backtest produced no predictions; check the panel length and folds")
    return pd.concat(frames, ignore_index=True)


def build_inventory_metrics(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    config: Config,
    service_level: float | None = None,
    *,
    planning_delay: int = 0,
    receipt_delay: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare status quo, naive-forecast, and model-forecast inventory policies.

    ``service_level`` overrides the configured target, which is useful for the
    sensitivity sweep. The status-quo policy does not use a service level.
    """
    target_service = (
        float(config.inventory.service_level) if service_level is None else float(service_level)
    )
    service_label = _format_service_level(target_service)
    rows = []
    for (fold, sku), group in predictions.groupby(["fold", "sku"], sort=False):
        sn = group[group["model"] == "Seasonal naive"].sort_values("week")
        gbm = group[group["model"] == "Quantile GBM"].sort_values("week")
        if sn.empty or gbm.empty:
            continue

        merged = sn[["week", "actual", "pred", "p10", "p90", "cutoff"]].merge(
            gbm[["week", "pred", "p10", "p90"]],
            on="week",
            suffixes=("_sn", "_gbm"),
        )
        if merged.empty:
            continue

        actual = merged["actual"].to_numpy(dtype=float)
        cutoff = pd.Timestamp(merged["cutoff"].iloc[0])
        history_rows = panel[
            (panel["sku"] == sku) & (panel["week"] < cutoff)
        ].sort_values("week")
        history = history_rows["demand"].to_numpy(dtype=float)
        lead_time = int(
            round(float(panel[panel["sku"] == sku]["lead_time_weeks"].median()))
        )
        # Use only pre-cutoff prices for the cost model; fall back to the full
        # panel only for a SKU with no prior observations.
        if not history_rows.empty and history_rows["unit_price"].notna().any():
            unit_price = float(history_rows["unit_price"].median())
        else:
            unit_price = float(panel[panel["sku"] == sku]["unit_price"].median())
        initial_inventory = float(np.mean(history[-4:]) * lead_time) if len(history) else 0.0

        sn_mean = merged["pred_sn"].to_numpy(dtype=float)
        lm_mean = merged["pred_gbm"].to_numpy(dtype=float)
        sn_sigma = sigma_from_interval(merged["p10_sn"], merged["p90_sn"])
        lm_sigma = sigma_from_interval(merged["p10_gbm"], merged["p90_gbm"])

        policies = [
            ("Status quo: seasonal naive + cover", sn_mean, sn_sigma, "baseline"),
            (f"Naive forecast + {service_label} newsvendor", sn_mean, sn_sigma, "newsvendor"),
            (
                f"SilkRoad Lens: quantile forecast + {service_label} newsvendor",
                lm_mean,
                lm_sigma,
                "newsvendor",
            ),
        ]

        for policy_name, mean, sigma, policy in policies:
            result = simulate_inventory(
                demand=actual,
                forecast_mean=mean,
                forecast_sigma=sigma,
                unit_price=unit_price,
                lead_time=lead_time + planning_delay,
                policy=policy,
                gross_margin=config.inventory.gross_margin,
                holding_cost_rate=config.inventory.holding_cost_rate,
                order_cost=config.inventory.order_cost,
                service_level=target_service,
                review_period=config.inventory.review_period_weeks,
                initial_inventory=initial_inventory,
                receipt_lead_time=None if receipt_delay is None else lead_time + receipt_delay,
                include_open_orders=receipt_delay is not None,
            )
            demand_total = float(np.sum(actual))
            rows.append(
                {
                    "fold": fold,
                    "sku": sku,
                    "policy": policy_name,
                    "demand": demand_total,
                    "sales": demand_total - result.stockout_units,
                    "avg_inventory": result.avg_inventory,
                    "unit_price": unit_price,
                    "unit_cost": unit_price * (1 - config.inventory.gross_margin),
                    "avg_inventory_value": result.avg_inventory
                    * unit_price
                    * (1 - config.inventory.gross_margin),
                    "stockout_units": result.stockout_units,
                    "stockout_cost": result.stockout_cost,
                    "holding_cost": result.holding_cost,
                    "order_cost": result.order_cost,
                    "total_cost": result.total_cost,
                    "orders": result.orders,
                    "lead_time_weeks": lead_time,
                    **(
                        {
                            "avg_in_transit_value": result.avg_in_transit
                            * unit_price
                            * (1 - config.inventory.gross_margin),
                        }
                        if receipt_delay is not None
                        else {}
                    ),
                }
            )

    if not rows:
        raise RuntimeError("Inventory simulation produced no rows")
    sku_metrics_df = pd.DataFrame(rows)
    return sku_metrics_df, aggregate_inventory(sku_metrics_df)


def build_inventory_sensitivity(
    predictions: pd.DataFrame, panel: pd.DataFrame, config: Config
) -> pd.DataFrame:
    """Re-run the policy comparison across service-level targets.

    This is the evidence behind the operating-point choice: it shows the
    fill-rate / inventory / cost frontier instead of presenting one number.
    """
    frames = []
    for level in config.inventory.sensitivity_levels:
        _, aggregate = build_inventory_metrics(
            predictions, panel, config, service_level=float(level)
        )
        table = aggregate.copy()
        table.insert(0, "service_level", float(level))
        frames.append(table)
    if not frames:
        raise RuntimeError("Inventory sensitivity sweep produced no rows")
    return pd.concat(frames, ignore_index=True)


def build_latest_forecast(
    panel: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, GlobalForecaster, pd.DataFrame]:
    """Fit on all visible history and forecast the next horizon."""
    stats = compute_sku_stats(panel)
    forecaster = GlobalForecaster(
        quantiles=config.forecast.quantiles,
        lags=config.model.lags,
        rolls=config.model.rolls,
        random_state=config.model.random_state,
        max_iter=config.model.max_iter,
        learning_rate=config.model.learning_rate,
        max_leaf_nodes=config.model.max_leaf_nodes,
        min_samples_leaf=config.model.min_samples_leaf,
    ).fit(
        panel,
        stats=stats,
        calibration_weeks=config.forecast.calibration_weeks,
        refit_full=True,
    )
    latest = forecaster.predict_panel(panel, horizon=config.forecast.horizon)
    return latest, forecaster, stats


def build_sku_summary(
    panel: pd.DataFrame,
    latest: pd.DataFrame,
    stats: pd.DataFrame,
    predictions: pd.DataFrame,
    forecast_metrics: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Create the planner-facing SKU table."""
    if latest.empty:
        return pd.DataFrame()

    best_model = str(forecast_metrics.sort_values("wape").iloc[0]["model"])
    accuracy = sku_metrics(predictions, best_model)

    recent_cutoff = panel["week"].max() - pd.Timedelta(weeks=13)
    recent_avg = (
        panel[panel["week"] > recent_cutoff].groupby("sku")["demand"].mean()
    )

    z = float(norm.ppf(config.inventory.service_level))
    rows = []
    for sku, group in latest.groupby("sku", sort=False):
        group = group.sort_values("week")
        if sku not in stats.index or group.empty:
            continue

        lead_time = int(round(float(stats.loc[sku, "lead_time_weeks"])))
        lead_time = max(1, min(lead_time, len(group)))
        lead_mean = float(group["pred"].iloc[:lead_time].sum())
        lead_sigma = float(
            np.sqrt(
                np.sum(
                    sigma_from_interval(
                        group["p10"].iloc[:lead_time], group["p90"].iloc[:lead_time]
                    )
                    ** 2
                )
            )
        )
        safety_stock = z * lead_sigma
        reorder_point = lead_mean + safety_stock
        review_period = max(1, config.inventory.review_period_weeks)
        target_stock = reorder_point + float(group["pred"].iloc[:review_period].sum())

        unit_price = float(stats.loc[sku, "unit_price"])
        unit_cost = unit_price * (1 - config.inventory.gross_margin)
        rows.append(
            {
                "sku": sku,
                "description": stats.loc[sku, "description"],
                "avg_weekly_demand": float(
                    recent_avg.get(sku, stats.loc[sku, "sku_mean"])
                ),
                "forecast_next_4w": float(group["pred"].iloc[:4].sum()),
                "forecast_next_12w": float(group["pred"].sum()),
                "lead_time_weeks": lead_time,
                "service_level": config.inventory.service_level,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "target_stock": target_stock,
                "recommended_order_steady": max(0.0, target_stock - lead_mean),
                "unit_price": unit_price,
                "unit_cost": unit_cost,
                "inventory_value_at_target": target_stock * unit_cost,
                "sku_cv": float(stats.loc[sku, "sku_cv"]),
                "sku_trend": float(stats.loc[sku, "sku_trend"]),
            }
        )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    high_value_cutoff = summary["inventory_value_at_target"].quantile(0.75)

    def risk_flag(row: pd.Series) -> str:
        flags = []
        if row["sku_cv"] > 1.0:
            flags.append("high volatility")
        if row["lead_time_weeks"] >= 5:
            flags.append("long lead time")
        if row["inventory_value_at_target"] >= high_value_cutoff:
            flags.append("high capital")
        return "; ".join(flags) if flags else "normal"

    summary["risk_flag"] = summary.apply(risk_flag, axis=1)
    summary = summary.merge(accuracy, on="sku", how="left")
    return summary.sort_values("inventory_value_at_target", ascending=False).reset_index(
        drop=True
    )


def run_pipeline(
    config: Config,
    force: bool = False,
    synthetic: bool = False,
) -> dict[str, pd.DataFrame | dict | str]:
    """Run the full pipeline and write all artifacts used by the app."""
    if synthetic:
        config.data.synthetic = True
    config.ensure_directories()

    panel, source = load_or_build_panel(config, force=force)
    validate_panel(panel)

    predictions = backtest_panel(panel, config)
    forecast_metrics = summarize_predictions(
        predictions, panel, season=config.forecast.season_length
    )
    inventory_sku, inventory_metrics = build_inventory_metrics(predictions, panel, config)
    inventory_sensitivity = build_inventory_sensitivity(predictions, panel, config)
    latest, _, stats = build_latest_forecast(panel, config)
    sku_summary = build_sku_summary(
        panel, latest, stats, predictions, forecast_metrics, config
    )

    reports_dir = config.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(reports_dir / "backtest_predictions.parquet", index=False)
    latest.to_parquet(reports_dir / "latest_forecast.parquet", index=False)
    forecast_metrics.to_csv(reports_dir / "forecast_metrics.csv", index=False)
    inventory_sku.to_csv(reports_dir / "inventory_sku_metrics.csv", index=False)
    inventory_metrics.to_csv(reports_dir / "inventory_metrics.csv", index=False)
    inventory_sensitivity.to_csv(reports_dir / "inventory_sensitivity.csv", index=False)
    sku_summary.to_csv(reports_dir / "sku_summary.csv", index=False)

    best = forecast_metrics.sort_values("wape").iloc[0]
    metadata = {
        "project": "SilkRoad Lens",
        "source": source,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_skus": int(panel["sku"].nunique()),
        "n_weeks": int(panel["week"].nunique()),
        "date_start": str(panel["week"].min().date()),
        "date_end": str(panel["week"].max().date()),
        "folds": int(config.forecast.folds),
        "horizon": int(config.forecast.horizon),
        "best_model": str(best["model"]),
        "best_wape": float(best["wape"]),
        "service_level": float(config.inventory.service_level),
        "gross_margin": float(config.inventory.gross_margin),
        "holding_cost_rate": float(config.inventory.holding_cost_rate),
        "order_cost": float(config.inventory.order_cost),
    }
    (reports_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    brief_path = write_brief(reports_dir)

    print("\nForecast metrics (lower WAPE is better)")
    print(forecast_metrics.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nInventory simulation")
    display = inventory_metrics[
        [
            "policy",
            "fill_rate",
            "avg_inventory_value",
            "stockout_cost",
            "total_cost",
            "cash_released_vs_baseline",
            "cost_savings_vs_baseline",
        ]
    ].copy()
    display["fill_rate"] = display["fill_rate"].map(lambda x: f"{x:.1%}")
    print(display.to_string(index=False, float_format=lambda x: f"{x:,.0f}"))

    print("\nService-level sensitivity (fill rate / inventory / total cost)")
    frontier = inventory_sensitivity[
        inventory_sensitivity["policy"].str.startswith("SilkRoad")
    ][["service_level", "fill_rate", "avg_inventory_value", "total_cost"]].copy()
    frontier["service_level"] = frontier["service_level"].map(lambda x: f"{x:.1%}")
    frontier["fill_rate"] = frontier["fill_rate"].map(lambda x: f"{x:.1%}")
    print(frontier.to_string(index=False, float_format=lambda x: f"{x:,.0f}"))
    print(f"\nPlanner brief: {brief_path}")
    print(f"Artifacts written to {reports_dir}")

    return {
        "panel": panel,
        "predictions": predictions,
        "forecast_metrics": forecast_metrics,
        "inventory_sku": inventory_sku,
        "inventory_metrics": inventory_metrics,
        "inventory_sensitivity": inventory_sensitivity,
        "latest_forecast": latest,
        "sku_summary": sku_summary,
        "metadata": metadata,
        "brief": str(brief_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SilkRoad Lens pipeline.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Use generated data")
    parser.add_argument("--force", action="store_true", help="Rebuild the processed panel")
    args = parser.parse_args()

    config = Config.load(args.config)
    run_pipeline(config, force=args.force, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
