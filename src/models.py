"""Forecasting models and evaluation metrics for M5 demand."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
try:
    from prophet import Prophet
except ImportError:
    Prophet = None

QUANTILES: tuple[float, float, float] = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class LightGBMConfig:
    """Hyperparameters for LightGBM quantile forecaster."""

    num_leaves: int = 128
    learning_rate: float = 0.05
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    n_estimators: int = 1000
    early_stopping_rounds: int = 50


class LightGBMForecaster:
    """LightGBM quantile forecaster for 28-day demand prediction."""

    def __init__(self, config: LightGBMConfig | None = None) -> None:
        """Initialize quantile models and configuration."""
        self.config: LightGBMConfig = config or LightGBMConfig()
        self.models: dict[float, lgb.LGBMRegressor] = {}
        self.feature_names: list[str] = []

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame,
        y_valid: pd.Series,
    ) -> None:
        """Train one LightGBM model per quantile."""
        self.feature_names = list(X_train.columns)
        for quantile in QUANTILES:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=quantile,
                num_leaves=self.config.num_leaves,
                learning_rate=self.config.learning_rate,
                feature_fraction=self.config.feature_fraction,
                bagging_fraction=self.config.bagging_fraction,
                n_estimators=self.config.n_estimators,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_valid, y_valid)],
                callbacks=[lgb.early_stopping(self.config.early_stopping_rounds, verbose=False)],
            )
            self.models[quantile] = model

    def predict(self, X_future: pd.DataFrame) -> pd.DataFrame:
        """Predict point and interval forecasts for future feature matrix."""
        if not self.models:
            raise RuntimeError("Model is not trained. Call train() first.")

        lower = self.models[0.1].predict(X_future)
        median = self.models[0.5].predict(X_future)
        upper = self.models[0.9].predict(X_future)

        result = pd.DataFrame(
            {
                "predicted": median,
                "lower_bound": lower,
                "upper_bound": upper,
            }
        )
        return result

    def feature_importances(self) -> pd.DataFrame:
        """Return feature importances from the median model."""
        if 0.5 not in self.models:
            raise RuntimeError("Median model is not trained.")
        importances = self.models[0.5].feature_importances_
        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)


class ProphetForecaster:
    """Prophet baseline forecaster for per-SKU seasonality benchmarking."""

    def __init__(self) -> None:
        """Initialize Prophet model placeholder."""
        self.model: Prophet | None = None

    def train(self, series: pd.DataFrame) -> None:
        """Train Prophet on a two-column DataFrame with ds and y."""
        required = {"ds", "y"}
        if not required.issubset(series.columns):
            raise ValueError("Prophet training data must include ds and y columns.")
        self.model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        self.model.fit(series)

    def predict(self, horizon_days: int = 28) -> pd.DataFrame:
        """Generate Prophet forecast for the specified horizon."""
        if self.model is None:
            raise RuntimeError("Prophet model is not trained. Call train() first.")
        future = self.model.make_future_dataframe(periods=horizon_days)
        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def evaluate(y_true: Iterable[float], y_pred: Iterable[float], weights: Iterable[float]) -> float:
    """Compute weighted RMSE (WRMSSE-style weighted error aggregate).

    Args:
        y_true: Observed values.
        y_pred: Predicted values.
        weights: Non-negative item weights.

    Returns:
        Weighted RMSE scalar where lower is better.
    """
    true_arr = np.asarray(list(y_true), dtype=float)
    pred_arr = np.asarray(list(y_pred), dtype=float)
    weight_arr = np.asarray(list(weights), dtype=float)

    if true_arr.shape != pred_arr.shape or true_arr.shape != weight_arr.shape:
        raise ValueError("y_true, y_pred, and weights must share the same shape.")

    if np.any(weight_arr < 0):
        raise ValueError("weights must be non-negative.")

    squared_error = np.square(true_arr - pred_arr)
    weighted_mse = np.sum(weight_arr * squared_error) / np.maximum(np.sum(weight_arr), 1e-12)
    return float(np.sqrt(weighted_mse))
