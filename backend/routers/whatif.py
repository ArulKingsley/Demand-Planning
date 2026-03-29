"""Scenario Lab (What-If) router logic."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import polars as pl
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df, ensure_feature_store, load_models
from backend.routers.forecast import forecast_endpoint
from backend.schemas import ForecastRequest, WhatIfRequest, WhatIfResponse, WhatIfForecast


router = APIRouter(prefix="/what-if", tags=["what-if"])

_TOP_LEVEL_CATEGORIES = {"FOODS", "HOBBIES", "HOUSEHOLD"}


def _scenario_multiplier_for_day(
    scenarios: list,
    day_index: int,
    horizon: int,
    old_price: float,
) -> tuple[float, bool]:
    """Compute multiplicative scenario adjustment for one forecast day."""
    multiplier = 1.0
    adjusted = False
    for scenario in scenarios:
        start_day = scenario.params.get("start_day", 0)
        end_day = scenario.params.get("end_day", horizon - 1)
        if day_index < start_day or day_index > end_day:
            continue

        if scenario.type == "price_change":
            change_pct = scenario.params.get("change_pct", 0)
            new_price = scenario.params.get("new_price")
            if new_price is None:
                new_price = old_price * (1.0 + change_pct / 100.0)

            if old_price > 0:
                delta = (float(new_price) - old_price) / old_price
                multiplier *= (1.0 - delta * 2.0)
            adjusted = True
        elif scenario.type == "promotion":
            multiplier *= 1.30
            adjusted = True
        elif scenario.type == "extreme_weather":
            multiplier *= 0.70
            adjusted = True

    return max(multiplier, 0.0), adjusted


def _category_what_if(
    payload: WhatIfRequest,
    cat_id: str,
    source_df: pl.DataFrame,
) -> WhatIfResponse:
    """Run what-if simulation at category level (aggregated across all items)."""
    cat_df = source_df.filter((pl.col("cat_id") == cat_id) & (pl.col("store_id") == payload.store_id)).sort("date")
    if len(cat_df) == 0:
        raise HTTPException(status_code=404, detail=f"No rows found for category '{cat_id}' in store '{payload.store_id}'.")

    daily = (
        cat_df.group_by("date")
        .agg(
            pl.col("units_sold").sum().alias("units_sold"),
            pl.col("sell_price").mean().alias("sell_price"),
        )
        .sort("date")
    )
    if len(daily) == 0:
        raise HTTPException(status_code=404, detail=f"No dated sales rows found for category '{cat_id}'.")

    last_date = daily["date"].max()
    sales_series = [float(v or 0.0) for v in daily["units_sold"].to_list()]
    recent_window = min(84, len(sales_series))
    recent_sales = sales_series[-recent_window:] if recent_window > 0 else sales_series

    overall_mean = float(np.mean(recent_sales)) if recent_sales else 0.0
    if overall_mean <= 0:
        overall_mean = float(np.mean(sales_series)) if sales_series else 0.0

    # Build weekday seasonal profile from recent data.
    weekday_buckets: dict[int, list[float]] = {i: [] for i in range(7)}
    recent_dates = daily["date"].tail(recent_window).to_list() if recent_window > 0 else daily["date"].to_list()
    for d, y in zip(recent_dates, recent_sales):
        weekday_buckets[d.weekday()].append(float(y))
    weekday_means = {
        k: (float(np.mean(v)) if v else overall_mean)
        for k, v in weekday_buckets.items()
    }

    recent_14 = float(np.mean(sales_series[-14:])) if len(sales_series) >= 14 else overall_mean
    prev_14 = float(np.mean(sales_series[-28:-14])) if len(sales_series) >= 28 else recent_14
    trend_ratio = recent_14 / max(prev_14, 1e-6)
    trend_ratio = max(0.85, min(1.20, trend_ratio))

    price_series = [float(v or 0.0) for v in daily["sell_price"].to_list()]
    valid_prices = [p for p in price_series if np.isfinite(p) and p > 0]
    old_price = float(np.mean(valid_prices[-14:])) if valid_prices else 1.0

    dates: list[str] = []
    baseline_pred: list[float] = []
    baseline_low: list[float] = []
    baseline_high: list[float] = []
    scenario_pred: list[float] = []
    scenario_low: list[float] = []
    scenario_high: list[float] = []
    adjusted_days: list[int] = []

    for i in range(payload.horizon):
        day = last_date + timedelta(days=i + 1)
        dates.append(day.strftime("%Y-%m-%d"))

        base = weekday_means.get(day.weekday(), overall_mean)
        drift = 1.0 + (trend_ratio - 1.0) * ((i + 1) / max(payload.horizon, 1))
        base_pred = max(float(base * drift), 0.0)

        baseline_pred.append(base_pred)
        baseline_low.append(max(base_pred * 0.82, 0.0))
        baseline_high.append(max(base_pred * 1.18, base_pred))

        multiplier, adjusted = _scenario_multiplier_for_day(payload.scenarios, i, payload.horizon, old_price)
        scenario_pred.append(max(base_pred * multiplier, 0.0))
        scenario_low.append(max(baseline_low[i] * multiplier, 0.0))
        scenario_high.append(max(baseline_high[i] * multiplier, scenario_pred[i]))
        if adjusted:
            adjusted_days.append(i)

    diffs = [s - b for s, b in zip(scenario_pred, baseline_pred)]
    total_base = sum(baseline_pred) if baseline_pred else 1.0
    total_scen = sum(scenario_pred)
    growth = ((total_scen / total_base) - 1.0) * 100 if total_base > 0 else 0.0

    from backend.runtime import estimate_elasticity, find_optimal_price
    elasticity = estimate_elasticity(price_series, sales_series)
    opt_price = find_optimal_price(old_price, float(np.mean(sales_series[-28:])) if sales_series else 0.0, elasticity)

    if growth > 5:
        recommendation = "stock_up"
    elif growth < -5:
        recommendation = "reduce_stock"
    else:
        recommendation = "hold"

    scenario_types = [s.type for s in payload.scenarios]
    ai_explanation = (
        f"For {cat_id} in {payload.store_id}, scenario demand changes by {growth:.1f}% over {payload.horizon} days. "
        f"Baseline total: {total_base:.0f} units; Scenario total: {total_scen:.0f} units. "
        f"Estimated elasticity: {elasticity:.2f}. "
        f"Recommendation: {recommendation.upper().replace('_', ' ')}."
    )

    return WhatIfResponse(
        item_id=None,
        cat_id=cat_id,
        store_id=payload.store_id,
        dates=dates,
        baseline={
            "predicted": baseline_pred,
            "upper_bound": baseline_high,
            "lower_bound": baseline_low,
        },
        scenario=WhatIfForecast(
            predicted=scenario_pred,
            upper_bound=scenario_high,
            lower_bound=scenario_low,
            externally_adjusted_days=sorted(set(adjusted_days)),
        ),
        difference=diffs,
        total_demand_change_pct=growth,
        total_baseline_units=total_base,
        total_scenario_units=total_scen,
        scenarios_applied=scenario_types,
        ai_explanation=ai_explanation,
        recommendation=recommendation,
        optimal_price=round(opt_price, 2),
        elasticity_score=round(elasticity, 2),
    )


@router.post("", response_model=WhatIfResponse)
@router.post("/", response_model=WhatIfResponse)
async def what_if_endpoint(payload: WhatIfRequest, request: Request) -> WhatIfResponse:
    """Compare baseline forecast with a manually overridden scenario."""
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    context = request.app.state.context
    
    # Lazy-load models if needed
    if context.get("lgbm_median") is None:
        load_models(context)
    
    model = context.get("lgbm_median")
    model_low = context.get("lgbm_low")
    model_high = context.get("lgbm_high")
    feature_cols = context.get("feature_columns")

    if master is None or fs_df is None:
        raise HTTPException(status_code=500, detail="System initializing or feature store missing.")

    requested_cat = (payload.cat_id or "").strip().upper()
    if not requested_cat and payload.item_id and payload.item_id.upper() in _TOP_LEVEL_CATEGORIES:
        requested_cat = payload.item_id.upper()

    if requested_cat:
        source_for_category = fs_df if fs_df is not None and len(fs_df) > 0 else master
        return _category_what_if(payload, requested_cat, source_for_category)

    if not payload.item_id:
        raise HTTPException(status_code=400, detail="Provide item_id for item-level what-if or cat_id for category mode.")

    # 1. Get Baseline Forecast
    baseline = await forecast_endpoint(
        ForecastRequest(item_id=payload.item_id, store_id=payload.store_id, horizon=payload.horizon),
        request
    )

    # 2. Extract Data (allow sparse combinations to still run what-if)
    sku_master = master.filter(
        (pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)
    ).sort("date")

    sku_features = fs_df.filter(
        (pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)
    ).sort("date")

    baseline_predicted = baseline.predicted if baseline.predicted else [p.predicted for p in baseline.points]
    baseline_upper = baseline.upper_bound if baseline.upper_bound else [p.upper_bound for p in baseline.points]
    baseline_lower = baseline.lower_bound if baseline.lower_bound else [p.lower_bound for p in baseline.points]

    if not baseline_predicted:
        raise HTTPException(status_code=500, detail="Baseline forecast returned no points.")

    if len(sku_master) > 0:
        last_date = sku_master["date"].max()
    elif len(sku_features) > 0 and "date" in sku_features.columns:
        last_date = sku_features["date"].max()
    elif baseline.points:
        last_date = baseline.points[0].date - timedelta(days=1)
    else:
        last_date = datetime.strptime(baseline.dates[0], "%Y-%m-%d").date() - timedelta(days=1)

    if len(sku_master) > 0 and "sell_price" in sku_master.columns:
        old_price_val = sku_master["sell_price"].tail(1)[0]
    elif len(sku_features) > 0 and "sell_price" in sku_features.columns:
        old_price_val = sku_features["sell_price"].tail(1)[0]
    else:
        old_price_val = None

    try:
        old_price = float(old_price_val)
        if not np.isfinite(old_price) or old_price <= 0:
            old_price = 1.0
    except Exception:
        old_price = 1.0

    if len(sku_master) > 0 and "units_sold" in sku_master.columns:
        historical_sales = [float(v) for v in sku_master["units_sold"].to_list() if v is not None]
    else:
        historical_sales = [float(v) for v in baseline_predicted if v is not None]

    if not historical_sales:
        historical_sales = [0.0]

    rolling_buffer = list(historical_sales[-28:]) if len(historical_sales) >= 28 else list(historical_sales)

    scenario_preds: list[float] = []
    scenario_low: list[float] = []
    scenario_high: list[float] = []
    adjusted_days: list[int] = []

    # If this item/store has no feature rows, apply scenario multipliers directly to baseline.
    if len(sku_features) == 0 or model is None or not feature_cols:
        for i in range(payload.horizon):
            base_pred = float(baseline_predicted[i]) if i < len(baseline_predicted) else float(baseline_predicted[-1])
            base_low = float(baseline_lower[i]) if i < len(baseline_lower) else base_pred * 0.8
            base_high = float(baseline_upper[i]) if i < len(baseline_upper) else base_pred * 1.2

            multiplier, adjusted = _scenario_multiplier_for_day(payload.scenarios, i, payload.horizon, old_price)
            scenario_preds.append(max(base_pred * multiplier, 0.0))
            scenario_low.append(max(base_low * multiplier, 0.0))
            scenario_high.append(max(base_high * multiplier, 0.0))
            if adjusted:
                adjusted_days.append(i)
    else:
        # Use pre-computed Feature Store row for recursive scenario simulation.
        base_X = sku_features.tail(1).select(feature_cols).to_pandas()
        for c in ["item_id", "store_id", "dept_id", "cat_id"]:
            if c in base_X.columns:
                base_X[c] = base_X[c].astype("category")

        current_date = last_date
        for i in range(payload.horizon):
            current_date += timedelta(days=1)
            X_day = base_X.copy()

            if "day_of_week" in X_day.columns:
                X_day["day_of_week"] = current_date.weekday()
            if "week_of_year" in X_day.columns:
                X_day["week_of_year"] = current_date.isocalendar()[1]
            if "day_of_month" in X_day.columns:
                X_day["day_of_month"] = current_date.day
            if "month" in X_day.columns:
                X_day["month"] = current_date.month
            if "is_weekend" in X_day.columns:
                X_day["is_weekend"] = 1 if current_date.weekday() >= 5 else 0

            stats_buffer = rolling_buffer if rolling_buffer else [0.0]
            if "lag_7" in X_day.columns:
                X_day["lag_7"] = float(np.mean(stats_buffer[-7:])) if len(stats_buffer) >= 7 else float(np.mean(stats_buffer))
            if "lag_14" in X_day.columns:
                X_day["lag_14"] = float(np.mean(stats_buffer[-14:])) if len(stats_buffer) >= 14 else float(np.mean(stats_buffer))
            if "lag_28" in X_day.columns:
                X_day["lag_28"] = float(np.mean(stats_buffer[-28:])) if len(stats_buffer) >= 28 else float(np.mean(stats_buffer))
            if "rolling_mean_7" in X_day.columns:
                X_day["rolling_mean_7"] = float(np.mean(stats_buffer[-7:])) if len(stats_buffer) >= 7 else float(np.mean(stats_buffer))
            if "rolling_mean_28" in X_day.columns:
                X_day["rolling_mean_28"] = float(np.mean(stats_buffer[-28:])) if len(stats_buffer) >= 28 else float(np.mean(stats_buffer))

            multiplier, adjusted = _scenario_multiplier_for_day(payload.scenarios, i, payload.horizon, old_price)

            # Apply direct feature override for price scenarios when possible.
            if any(s.type == "price_change" for s in payload.scenarios):
                for scenario in payload.scenarios:
                    if scenario.type != "price_change":
                        continue
                    start_day = scenario.params.get("start_day", 0)
                    end_day = scenario.params.get("end_day", payload.horizon - 1)
                    if i < start_day or i > end_day:
                        continue

                    change_pct = scenario.params.get("change_pct", 0)
                    new_price = scenario.params.get("new_price")
                    if new_price is None:
                        new_price = old_price * (1.0 + change_pct / 100.0)
                    if "sell_price" in X_day.columns:
                        X_day["sell_price"] = new_price
                    if "price_change_pct" in X_day.columns:
                        X_day["price_change_pct"] = change_pct / 100.0

            pred = model.predict(X_day)[0] * multiplier
            pred = max(float(pred), 0.0)

            pred_l = model_low.predict(X_day)[0] * multiplier if model_low else pred * 0.8
            pred_h = model_high.predict(X_day)[0] * multiplier if model_high else pred * 1.2

            scenario_preds.append(pred)
            scenario_low.append(max(float(pred_l), 0.0))
            scenario_high.append(max(float(pred_h), 0.0))
            if adjusted:
                adjusted_days.append(i)

            rolling_buffer.append(pred)

    # 3. Calculate Differences
    diffs = [s - b for s, b in zip(scenario_preds, baseline_predicted)]
    total_base = sum(baseline_predicted) if baseline_predicted else 1.0
    total_scen = sum(scenario_preds)
    growth = ((total_scen / total_base) - 1.0) * 100 if total_base > 0 else 0.0

    # 4. Price Optimization (Level 3 Upgrade)
    from backend.runtime import estimate_elasticity, find_optimal_price
    hist_prices = sku_master["sell_price"].to_list() if "sell_price" in sku_master.columns else [old_price] * len(historical_sales)
    elasticity = estimate_elasticity(hist_prices, historical_sales)
    opt_price = find_optimal_price(old_price, float(np.mean(historical_sales[-28:])), elasticity)

    # 5. Generate recommendation
    if growth > 5:
        recommendation = "stock_up"
    elif growth < -5:
        recommendation = "reduce_stock"
    else:
        recommendation = "hold"

    # 6. AI Explanation
    scenario_types = [s.type for s in payload.scenarios]
    ai_explanation = (
        f"Under the {', '.join(scenario_types)} scenario(s), total demand is projected to change by "
        f"{growth:.1f}% over the {payload.horizon}-day horizon. "
        f"Baseline total: {total_base:.0f} units, Scenario total: {total_scen:.0f} units. "
        f"Estimated Price Elasticity: {elasticity:.2f}. "
        f"{'Price optimization suggests target: $' + f'{opt_price:.2f}' if 'price_change' in scenario_types else ''} "
        f"Recommendation: {recommendation.upper().replace('_', ' ')}."
    )

    return WhatIfResponse(
        item_id=payload.item_id,
        cat_id=None,
        store_id=payload.store_id,
        dates=baseline.dates if baseline.dates else [p.date.strftime("%Y-%m-%d") for p in baseline.points],
        baseline=baseline,
        scenario=WhatIfForecast(
            predicted=scenario_preds,
            upper_bound=scenario_high,
            lower_bound=scenario_low,
            externally_adjusted_days=list(set(adjusted_days))
        ),
        difference=diffs,
        total_demand_change_pct=growth,
        total_baseline_units=total_base,
        total_scenario_units=total_scen,
        scenarios_applied=scenario_types,
        ai_explanation=ai_explanation,
        recommendation=recommendation,
        optimal_price=round(opt_price, 2),
        elasticity_score=round(elasticity, 2)
    )
