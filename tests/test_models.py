"""Forecast model, baseline, and metric tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silkroad_lens.data.synthetic import generate_synthetic_panel
from silkroad_lens.features.build import compute_sku_stats
from silkroad_lens.models.baselines import (
    drift,
    moving_average,
    seasonal_naive,
    seasonal_naive_interval,
)
from silkroad_lens.models.forecaster import GlobalForecaster
from silkroad_lens.models.metrics import (
    bias,
    interval_coverage,
    mase,
    pinball_loss,
    wape,
)


def test_baselines_are_nonnegative_and_repeat_season() -> None:
    history = np.arange(1, 61, dtype=float)
    seasonal = seasonal_naive(history, horizon=5, season=12)
    assert np.allclose(seasonal, history[-12 : -12 + 5])
    assert (moving_average(history, 5) >= 0).all()
    assert (drift(history, 5) >= 0).all()


def test_seasonal_naive_interval_is_ordered() -> None:
    rng = np.random.default_rng(3)
    history = rng.gamma(shape=3, scale=10, size=80)
    point, lower, upper, sigma = seasonal_naive_interval(history, horizon=6)
    assert np.all(lower <= point)
    assert np.all(point <= upper)
    assert sigma > 0


def test_metrics_on_known_values() -> None:
    actual = np.array([10.0, 20.0, 30.0])
    predicted = np.array([12.0, 18.0, 33.0])
    assert wape(actual, predicted) == 7.0 / 60.0
    assert bias(actual, predicted) == 3.0 / 60.0
    assert interval_coverage(actual, np.array([5, 15, 25]), np.array([15, 25, 35])) == 1.0
    assert pinball_loss(actual, predicted, 0.5) > 0
    assert mase(actual, predicted, np.arange(1, 30, dtype=float), season=4) > 0


def test_quantile_forecaster_is_ordered_and_calibrated() -> None:
    panel = generate_synthetic_panel(n_skus=4, n_weeks=70, seed=21)
    stats = compute_sku_stats(panel)
    forecaster = GlobalForecaster(
        quantiles=(0.1, 0.5, 0.9),
        lags=(1, 2, 4),
        rolls=(4,),
        max_iter=30,
        random_state=7,
    ).fit(panel, stats=stats, calibration_weeks=8)

    sku = panel["sku"].iloc[0]
    history = panel[panel["sku"] == sku].sort_values("week")["demand"].to_numpy()
    weeks = pd.date_range(
        panel["week"].max() + pd.Timedelta(weeks=1), periods=8, freq="W-MON"
    )
    forecast = forecaster.predict(history, weeks, stats.loc[sku])

    assert len(forecast) == 8
    assert (forecast["p10"] <= forecast["pred"]).all()
    assert (forecast["pred"] <= forecast["p90"]).all()
    assert (forecast[["p10", "pred", "p90"]] >= 0).all().all()
    assert forecaster.cqr_adjustment_ >= 0


def test_forecaster_rejects_wrong_quantile_count() -> None:
    try:
        GlobalForecaster(quantiles=(0.1, 0.9))
    except ValueError as error:
        assert "three quantiles" in str(error)
    else:
        raise AssertionError("Expected a ValueError")
