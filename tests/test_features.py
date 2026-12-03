"""Leakage and feature-construction tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silkroad_lens.data.synthetic import generate_synthetic_panel
from silkroad_lens.features.build import (
    build_training_frame,
    compute_sku_stats,
    feature_columns,
    make_feature_row,
)


def test_make_feature_row_uses_only_past_values() -> None:
    history = np.arange(1, 11, dtype=float)
    stats = {
        "unit_price": 5.0,
        "lead_time_weeks": 4.0,
        "sku_mean": 5.5,
        "sku_std": 2.9,
        "sku_cv": 0.53,
        "sku_trend": 1.0,
    }
    row = make_feature_row(
        history,
        week="2024-03-04",
        promo=0.0,
        stats_row=stats,
        lags=(1, 2, 4),
        rolls=(4,),
    )
    assert row["lag_1"] == 10.0
    assert row["lag_2"] == 9.0
    assert row["lag_4"] == 7.0
    assert row["roll_mean_4"] == np.mean([7, 8, 9, 10])
    assert row["promo"] == 0.0


def test_training_frame_lag_is_strictly_previous_week() -> None:
    panel = generate_synthetic_panel(n_skus=2, n_weeks=24, seed=5)
    stats = compute_sku_stats(panel)
    frame = build_training_frame(
        panel, stats=stats, lags=(1, 2), rolls=(4,), min_history=0
    ).sort_values(["sku", "week"])

    for _, group in frame.groupby("sku"):
        group = group.sort_values("week")
        previous = group["demand"].shift(1)
        valid = previous.notna()
        assert np.allclose(group.loc[valid, "lag_1"], previous[valid])


def test_future_values_do_not_change_past_features() -> None:
    panel = generate_synthetic_panel(n_skus=1, n_weeks=30, seed=9)
    stats = compute_sku_stats(panel)
    original = build_training_frame(
        panel, stats=stats, lags=(1, 2), rolls=(4,), min_history=0
    ).sort_values("week")

    mutated = panel.copy()
    cutoff = mutated["week"].max() - pd.Timedelta(weeks=3)
    mutated.loc[mutated["week"] > cutoff, "demand"] = 999_999
    mutated_stats = compute_sku_stats(mutated)
    changed = build_training_frame(
        mutated, stats=mutated_stats, lags=(1, 2), rolls=(4,), min_history=0
    ).sort_values("week")

    before = original[original["week"] <= cutoff].reset_index(drop=True)
    after = changed[changed["week"] <= cutoff].reset_index(drop=True)
    for column in ("lag_1", "lag_2", "roll_mean_4", "roll_std_4"):
        assert np.allclose(before[column], after[column], equal_nan=True)


def test_feature_columns_match_training_frame() -> None:
    panel = generate_synthetic_panel(n_skus=2, n_weeks=24, seed=5)
    stats = compute_sku_stats(panel)
    columns = feature_columns((1, 2), (4,))
    frame = build_training_frame(
        panel, stats=stats, lags=(1, 2), rolls=(4,), min_history=0
    )
    assert set(columns) == set(frame.columns) - {
        "sku",
        "week",
        "demand",
        "revenue",
        "description",
        "stockout",
        "week_idx",
    }
