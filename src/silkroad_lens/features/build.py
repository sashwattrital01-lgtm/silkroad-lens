"""Leakage-safe feature construction.

All demand features are computed from weeks strictly before the target week.
The same feature-row function is used for training and recursive forecasting,
which keeps offline and online logic aligned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 4, 8, 13, 26, 52)
DEFAULT_ROLLS = (4, 8, 13)


def _slope(values: pd.Series) -> float:
    y = np.asarray(values, dtype=float)
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def compute_sku_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute static SKU features from the data available at training time."""
    grouped = panel.groupby("sku", sort=False)
    stats = grouped.agg(
        sku_mean=("demand", "mean"),
        sku_std=("demand", "std"),
        sku_total=("demand", "sum"),
        unit_price=("unit_price", "median"),
        lead_time_weeks=("lead_time_weeks", "median"),
        description=("description", "first"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )
    stats["sku_std"] = stats["sku_std"].fillna(0.0)
    stats["sku_cv"] = (stats["sku_std"] / stats["sku_mean"].replace(0, np.nan)).fillna(0.0)
    stats["sku_trend"] = grouped["demand"].apply(_slope)
    stats["sku_trend"] = (
        stats["sku_trend"] / stats["sku_mean"].replace(0, np.nan)
    ).fillna(0.0)
    return stats


def feature_columns(lags: tuple[int, ...], rolls: tuple[int, ...]) -> list[str]:
    columns = [f"lag_{lag}" for lag in lags]
    columns += [f"roll_mean_{window}" for window in rolls]
    columns += [f"roll_std_{window}" for window in rolls]
    columns += [
        "week_sin",
        "week_cos",
        "month",
        "quarter",
        "unit_price",
        "lead_time_weeks",
        "sku_mean",
        "sku_std",
        "sku_cv",
        "sku_trend",
        "promo",
    ]
    return columns


def build_training_frame(
    panel: pd.DataFrame,
    stats: pd.DataFrame | None = None,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolls: tuple[int, ...] = DEFAULT_ROLLS,
    min_history: int = 8,
) -> pd.DataFrame:
    """Build a supervised frame where every demand feature is lagged."""
    frame = panel.sort_values(["sku", "week"]).reset_index(drop=True).copy()
    if stats is None:
        stats = compute_sku_stats(frame)

    grouped = frame.groupby("sku", sort=False)["demand"]
    for lag in lags:
        frame[f"lag_{lag}"] = grouped.shift(lag)

    for window in rolls:
        min_periods = max(2, window // 2)
        frame[f"roll_mean_{window}"] = frame.groupby("sku", sort=False)["demand"].transform(
            lambda s, w=window, mp=min_periods: s.shift(1).rolling(w, min_periods=mp).mean()
        )
        frame[f"roll_std_{window}"] = frame.groupby("sku", sort=False)["demand"].transform(
            lambda s, w=window, mp=min_periods: s.shift(1).rolling(w, min_periods=mp).std()
        )

    iso = frame["week"].dt.isocalendar()
    frame["week_sin"] = np.sin(2 * np.pi * iso["week"].astype(float) / 52.18)
    frame["week_cos"] = np.cos(2 * np.pi * iso["week"].astype(float) / 52.18)
    frame["month"] = frame["week"].dt.month
    frame["quarter"] = frame["week"].dt.quarter

    # Use stats from the training window, not columns computed on the full panel.
    static = stats[
        ["sku_mean", "sku_std", "sku_cv", "sku_trend", "unit_price", "lead_time_weeks"]
    ].copy()
    frame = frame.drop(columns=["unit_price", "lead_time_weeks"], errors="ignore")
    frame = frame.merge(static, left_on="sku", right_index=True, how="left")
    frame["promo"] = frame.get("promo", 0).fillna(0).astype(float)

    frame = frame[frame["week_idx"] >= min_history].copy()
    frame = frame.dropna(subset=["demand"]).reset_index(drop=True)
    return frame


def make_feature_row(
    history: np.ndarray | list[float],
    week: pd.Timestamp | str,
    promo: float,
    stats_row: pd.Series | dict,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolls: tuple[int, ...] = DEFAULT_ROLLS,
) -> dict[str, float]:
    """Build one feature row from the demand history available before ``week``."""
    values = np.asarray(history, dtype=float)
    n = len(values)
    row: dict[str, float] = {}

    for lag in lags:
        row[f"lag_{lag}"] = float(values[-lag]) if n >= lag else np.nan

    for window in rolls:
        recent = values[-window:] if n > 0 else np.array([], dtype=float)
        if len(recent) == 0:
            row[f"roll_mean_{window}"] = np.nan
            row[f"roll_std_{window}"] = np.nan
        elif len(recent) == 1:
            row[f"roll_mean_{window}"] = float(recent[0])
            row[f"roll_std_{window}"] = 0.0
        else:
            row[f"roll_mean_{window}"] = float(np.mean(recent))
            row[f"roll_std_{window}"] = float(np.std(recent, ddof=1))

    week_ts = pd.Timestamp(week)
    iso_week = week_ts.isocalendar().week
    row["week_sin"] = float(np.sin(2 * np.pi * iso_week / 52.18))
    row["week_cos"] = float(np.cos(2 * np.pi * iso_week / 52.18))
    row["month"] = float(week_ts.month)
    row["quarter"] = float(week_ts.quarter)
    row["unit_price"] = float(stats_row["unit_price"])
    row["lead_time_weeks"] = float(stats_row["lead_time_weeks"])
    row["sku_mean"] = float(stats_row["sku_mean"])
    row["sku_std"] = float(stats_row["sku_std"])
    row["sku_cv"] = float(stats_row["sku_cv"])
    row["sku_trend"] = float(stats_row["sku_trend"])
    row["promo"] = float(promo)
    return row
