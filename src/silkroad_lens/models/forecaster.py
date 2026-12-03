"""Global gradient-boosted forecaster with recursive multi-step prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features.build import (
    DEFAULT_LAGS,
    DEFAULT_ROLLS,
    build_training_frame,
    compute_sku_stats,
    feature_columns,
    make_feature_row,
)


class GlobalForecaster:
    """One model across all SKUs, with static SKU features and lagged demand.

    Quantile models provide a predictive distribution. A split-conformal
    adjustment widens the 80% interval using a held-out calibration window.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        lags: tuple[int, ...] = DEFAULT_LAGS,
        rolls: tuple[int, ...] = DEFAULT_ROLLS,
        random_state: int = 42,
        max_iter: int = 250,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
    ) -> None:
        if len(quantiles) != 3:
            raise ValueError("GlobalForecaster expects exactly three quantiles")
        self.quantiles = tuple(sorted(quantiles))
        self.lags = lags
        self.rolls = rolls
        self.random_state = random_state
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf

        self.models_: dict[float, HistGradientBoostingRegressor] = {}
        self.stats_: pd.DataFrame | None = None
        self.feature_columns_: list[str] = []
        self.cqr_adjustment_: float = 0.0

    def _new_model(self, quantile: float) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=0.1,
            early_stopping=False,
            random_state=self.random_state,
        )

    def fit(
        self,
        panel: pd.DataFrame,
        stats: pd.DataFrame | None = None,
        calibration_weeks: int = 12,
        refit_full: bool = False,
    ) -> GlobalForecaster:
        if stats is None:
            stats = compute_sku_stats(panel)
        self.stats_ = stats.copy()
        self.feature_columns_ = feature_columns(self.lags, self.rolls)

        frame = build_training_frame(panel, stats=stats, lags=self.lags, rolls=self.rolls)
        if frame.empty:
            raise ValueError("No training rows available after feature construction")

        max_week = frame["week"].max()
        calib_start = max_week - pd.Timedelta(weeks=calibration_weeks)
        proper = frame[frame["week"] < calib_start].copy()
        calibration = frame[frame["week"] >= calib_start].copy()

        if calibration_weeks <= 0 or len(proper) < 100 or len(calibration) < 30:
            proper = frame
            calibration = frame.iloc[0:0].copy()

        self.models_ = {}
        for quantile in self.quantiles:
            model = self._new_model(quantile)
            model.fit(proper[self.feature_columns_], proper["demand"].to_numpy())
            self.models_[quantile] = model

        self.cqr_adjustment_ = 0.0
        if len(calibration) >= 30:
            low_q, _, high_q = self.quantiles
            low = self.models_[low_q].predict(calibration[self.feature_columns_])
            high = self.models_[high_q].predict(calibration[self.feature_columns_])
            actual = calibration["demand"].to_numpy()
            scores = np.maximum(low - actual, actual - high)
            # 80% target interval -> 80th percentile conformity score
            self.cqr_adjustment_ = float(max(0.0, np.quantile(scores, 0.8)))

        if refit_full:
            # Use all visible history for the final production forecast while
            # keeping the conformal adjustment learned on the calibration window.
            for quantile in self.quantiles:
                model = self._new_model(quantile)
                model.fit(frame[self.feature_columns_], frame["demand"].to_numpy())
                self.models_[quantile] = model

        return self

    def predict(
        self,
        history: np.ndarray | list[float],
        weeks: list[pd.Timestamp] | pd.DatetimeIndex | np.ndarray,
        stats_row: pd.Series | dict,
        promo: np.ndarray | list[float] | None = None,
    ) -> pd.DataFrame:
        """Recursively forecast a horizon, feeding the median back as history."""
        if not self.models_:
            raise RuntimeError("Call fit() before predict()")

        week_list = [pd.Timestamp(week) for week in weeks]
        promo_values = (
            np.zeros(len(week_list), dtype=float) if promo is None else np.asarray(promo, float)
        )
        history_values = list(np.asarray(history, dtype=float))
        low_q, mid_q, high_q = self.quantiles
        rows = []

        for step, (week, promo_value) in enumerate(
            zip(week_list, promo_values, strict=False), start=1
        ):
            feature_row = make_feature_row(
                history_values,
                week,
                float(promo_value),
                stats_row,
                lags=self.lags,
                rolls=self.rolls,
            )
            features = pd.DataFrame([feature_row], columns=self.feature_columns_)
            low = float(self.models_[low_q].predict(features)[0])
            mid = float(self.models_[mid_q].predict(features)[0])
            high = float(self.models_[high_q].predict(features)[0])
            low, mid, high = sorted([low, mid, high])

            low = max(0.0, low - self.cqr_adjustment_)
            high = max(0.0, high + self.cqr_adjustment_)
            mid = max(0.0, mid)
            low = min(low, mid)
            high = max(high, mid)

            rows.append(
                {
                    "week": week,
                    "horizon_step": step,
                    "pred": mid,
                    "p10": low,
                    "p90": high,
                }
            )
            history_values.append(mid)

        return pd.DataFrame(rows)

    def predict_panel(
        self,
        panel: pd.DataFrame,
        horizon: int = 12,
        last_week: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Forecast every SKU from the latest observed week."""
        if self.stats_ is None:
            self.stats_ = compute_sku_stats(panel)
        last_week = panel["week"].max() if last_week is None else pd.Timestamp(last_week)
        future_weeks = pd.date_range(
            last_week + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON"
        )

        rows = []
        visible = panel[panel["week"] <= last_week]
        for sku, group in visible.groupby("sku"):
            if sku not in self.stats_.index:
                continue
            group = group.sort_values("week")
            history = group["demand"].to_numpy()
            stats_row = self.stats_.loc[sku]
            forecasts = self.predict(
                history,
                future_weeks,
                stats_row,
                promo=np.zeros(horizon),
            )
            forecasts["sku"] = sku
            forecasts["description"] = stats_row["description"]
            forecasts["unit_price"] = float(stats_row["unit_price"])
            forecasts["lead_time_weeks"] = int(round(float(stats_row["lead_time_weeks"])))
            rows.append(forecasts)

        if not rows:
            return pd.DataFrame(
                columns=[
                    "sku",
                    "week",
                    "horizon_step",
                    "pred",
                    "p10",
                    "p90",
                    "description",
                    "unit_price",
                    "lead_time_weeks",
                ]
            )
        return pd.concat(rows, ignore_index=True)
