"""Simple, hard-to-beat baselines."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def seasonal_naive(history: np.ndarray | list[float], horizon: int, season: int = 52) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    if len(values) >= season:
        base = values[-season:]
        return np.array([base[i % season] for i in range(horizon)], dtype=float)
    if len(values) >= 4:
        base = values[-4:]
        return np.array([base[i % 4] for i in range(horizon)], dtype=float)
    return np.repeat(values[-1], horizon).astype(float)


def moving_average(
    history: np.ndarray | list[float], horizon: int, window: int = 4
) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    effective = min(window, len(values))
    return np.repeat(float(np.mean(values[-effective:])), horizon)


def drift(history: np.ndarray | list[float], horizon: int) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    if len(values) < 2:
        return np.repeat(values[-1], horizon).astype(float)
    slope = (values[-1] - values[0]) / (len(values) - 1)
    steps = np.arange(1, horizon + 1, dtype=float)
    return np.maximum(0.0, values[-1] + slope * steps)


def _normal_interval(
    forecast: np.ndarray, sigma: float, coverage: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    z = float(norm.ppf(0.5 + coverage / 2))
    lower = np.maximum(0.0, forecast - z * sigma)
    upper = np.maximum(lower, forecast + z * sigma)
    return lower, upper


def seasonal_naive_interval(
    history: np.ndarray | list[float],
    horizon: int,
    season: int = 52,
    coverage: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(history, dtype=float)
    forecast = seasonal_naive(values, horizon, season=season)
    if len(values) > season:
        residuals = values[season:] - values[:-season]
    elif len(values) > 1:
        residuals = np.diff(values)
    else:
        residuals = np.array([0.0])
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
    if sigma <= 0:
        sigma = max(1.0, 0.2 * float(np.mean(values))) if len(values) else 1.0
    lower, upper = _normal_interval(forecast, sigma, coverage)
    return forecast, lower, upper, sigma


def moving_average_interval(
    history: np.ndarray | list[float],
    horizon: int,
    window: int = 4,
    coverage: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(history, dtype=float)
    forecast = moving_average(values, horizon, window=window)
    recent = values[-(window * 3) :] if len(values) else np.array([0.0])
    sigma = float(np.std(recent, ddof=1)) if len(recent) > 1 else 0.0
    if sigma <= 0:
        sigma = max(1.0, 0.2 * float(np.mean(values))) if len(values) else 1.0
    lower, upper = _normal_interval(forecast, sigma, coverage)
    return forecast, lower, upper, sigma


def drift_interval(
    history: np.ndarray | list[float],
    horizon: int,
    coverage: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(history, dtype=float)
    forecast = drift(values, horizon)
    if len(values) > 1:
        sigma = float(np.std(np.diff(values), ddof=1))
    else:
        sigma = 0.0
    if sigma <= 0:
        sigma = max(1.0, 0.2 * float(np.mean(values))) if len(values) else 1.0
    lower, upper = _normal_interval(forecast, sigma, coverage)
    return forecast, lower, upper, sigma


def baseline_forecasts(
    history: np.ndarray | list[float],
    horizon: int,
    season: int = 52,
    coverage: float = 0.8,
) -> dict[str, dict[str, np.ndarray]]:
    """Return point and interval forecasts for all baselines."""
    sn, sn_lo, sn_hi, _ = seasonal_naive_interval(history, horizon, season, coverage)
    ma, ma_lo, ma_hi, _ = moving_average_interval(history, horizon, coverage=coverage)
    dr, dr_lo, dr_hi, _ = drift_interval(history, horizon, coverage)
    return {
        "Seasonal naive": {"pred": sn, "p10": sn_lo, "p90": sn_hi},
        "Moving average": {"pred": ma, "p10": ma_lo, "p90": ma_hi},
        "Drift": {"pred": dr, "p10": dr_lo, "p90": dr_hi},
    }
