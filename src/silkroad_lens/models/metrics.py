"""Forecast evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.sum(np.abs(actual))
    if denominator <= 0:
        return float("nan")
    return float(np.sum(np.abs(actual - predicted)) / denominator)


def mase(
    actual: np.ndarray,
    predicted: np.ndarray,
    train_history: np.ndarray,
    season: int = 52,
) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    train_history = np.asarray(train_history, dtype=float)
    mae = float(np.mean(np.abs(actual - predicted)))
    if len(train_history) > season:
        scale = float(np.mean(np.abs(train_history[season:] - train_history[:-season])))
    elif len(train_history) > 1:
        scale = float(np.mean(np.abs(np.diff(train_history))))
    else:
        return float("nan")
    if scale <= 0:
        return float("nan")
    return mae / scale


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.sum(actual)
    if denominator <= 0:
        return float("nan")
    return float(np.sum(predicted - actual) / denominator)


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    diff = actual - predicted
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def interval_coverage(
    actual: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean((actual >= lower) & (actual <= upper)))


def summarize_predictions(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    season: int = 52,
) -> pd.DataFrame:
    """Aggregate point and interval metrics by model."""
    rows = []
    for model, group in predictions.groupby("model", sort=False):
        actual = group["actual"].to_numpy(dtype=float)
        predicted = group["pred"].to_numpy(dtype=float)
        mases = []
        for (_, _), sub in group.groupby(["fold", "sku"], sort=False):
            cutoff = pd.Timestamp(sub["cutoff"].iloc[0])
            history = panel[
                (panel["sku"] == sub["sku"].iloc[0]) & (panel["week"] < cutoff)
            ]["demand"].to_numpy(dtype=float)
            value = mase(
                sub["actual"].to_numpy(dtype=float),
                sub["pred"].to_numpy(dtype=float),
                history,
                season=season,
            )
            if not np.isnan(value):
                mases.append(value)

        row = {
            "model": model,
            "n": int(len(group)),
            "wape": wape(actual, predicted),
            "mase": float(np.mean(mases)) if mases else float("nan"),
            "bias": bias(actual, predicted),
            "pinball_80": float("nan"),
            "coverage_80": float("nan"),
        }
        mask = group["p10"].notna() & group["p90"].notna()
        if mask.any():
            interval = group.loc[mask]
            y = interval["actual"].to_numpy(dtype=float)
            low = interval["p10"].to_numpy(dtype=float)
            high = interval["p90"].to_numpy(dtype=float)
            row["pinball_80"] = 0.5 * (
                pinball_loss(y, low, 0.1) + pinball_loss(y, high, 0.9)
            )
            row["coverage_80"] = interval_coverage(y, low, high)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def sku_metrics(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    """Per-SKU accuracy for one model, useful for the planner cockpit."""
    subset = predictions[predictions["model"] == model]
    rows = []
    for sku, group in subset.groupby("sku", sort=False):
        rows.append(
            {
                "sku": sku,
                "wape": wape(
                    group["actual"].to_numpy(dtype=float),
                    group["pred"].to_numpy(dtype=float),
                ),
                "bias": bias(
                    group["actual"].to_numpy(dtype=float),
                    group["pred"].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame(rows)
