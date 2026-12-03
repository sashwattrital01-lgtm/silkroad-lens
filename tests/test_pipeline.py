"""Small end-to-end pipeline test.

This is intentionally tiny (4 SKUs, 62 weeks) so it can run in CI without the
45 MB public workbook. The real pipeline is exercised by the Makefile/run.ps1
commands against UCI Online Retail II.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from silkroad_lens.config import Config
from silkroad_lens.pipeline import run_pipeline


def _config(root: Path) -> Config:
    return Config.from_dict(
        {
            "paths": {
                "raw_data": "data/raw/does_not_exist.xlsx",
                "processed_data": "data/processed/weekly_demand.parquet",
                "reports_dir": "reports",
            },
            "data": {
                "synthetic": True,
                "synthetic_skus": 4,
                "synthetic_weeks": 62,
                "top_n_skus": 4,
                "min_history_weeks": 20,
                "min_total_demand": 100,
            },
            "forecast": {
                "horizon": 4,
                "folds": 2,
                "season_length": 52,
                "calibration_weeks": 8,
                "quantiles": [0.1, 0.5, 0.9],
            },
            "model": {
                "max_iter": 20,
                "learning_rate": 0.08,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 5,
                "lags": [1, 2, 4],
                "rolls": [4],
            },
            "inventory": {
                "lead_time_weeks": 3,
                "service_level": 0.99,
                "sensitivity_levels": [0.95, 0.99],
            },
        },
        root=root,
    )


def test_pipeline_produces_all_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_pipeline(config, force=True, synthetic=True)

    metrics = result["forecast_metrics"]
    inventory = result["inventory_metrics"]
    sensitivity = result["inventory_sensitivity"]
    latest = result["latest_forecast"]
    summary = result["sku_summary"]

    assert isinstance(metrics, pd.DataFrame)
    assert set(metrics["model"]) == {
        "Seasonal naive",
        "Moving average",
        "Drift",
        "Quantile GBM",
    }
    assert metrics["wape"].notna().all()
    assert set(inventory["policy"]) == {
        "Status quo: seasonal naive + cover",
        "Naive forecast + 99% newsvendor",
        "SilkRoad Lens: quantile forecast + 99% newsvendor",
    }
    assert len(sensitivity) == 6
    assert latest["sku"].nunique() == 4
    assert len(latest) == 16
    assert len(summary) == 4

    reports = tmp_path / "reports"
    for name in (
        "backtest_predictions.parquet",
        "latest_forecast.parquet",
        "forecast_metrics.csv",
        "inventory_metrics.csv",
        "inventory_sensitivity.csv",
        "inventory_sku_metrics.csv",
        "sku_summary.csv",
        "run_metadata.json",
        "weekly_brief.md",
    ):
        assert (reports / name).exists(), name

    brief = (reports / "weekly_brief.md").read_text(encoding="utf-8")
    assert "# SilkRoad Lens · Weekly Planning Brief" in brief
    assert "This week at a glance" in brief
    assert "Planner actions" in brief
    assert re.search(r"\bnan\b", brief, flags=re.IGNORECASE) is None
