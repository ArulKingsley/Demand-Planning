"""Scenario Lab (What-If) router logic."""

from __future__ import annotations

from datetime import timedelta
import numpy as np
import polars as pl
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df, ensure_feature_store, load_models
from backend.routers.forecast import forecast_endpoint
from backend.schemas import ForecastRequest, WhatIfRequest, WhatIfResponse, WhatIfForecast


router = APIRouter(prefix="/what-if", tags=["what-if"])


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

    if master is None or model is None or fs_df is None:
        raise HTTPException(status_code=500, detail="System initializing or models/feature_store missing.")

    # 1. Get Baseline Forecast
    baseline = await forecast_endpoint(
        ForecastRequest(item_id=payload.item_id, store_id=payload.store_id, horizon=payload.horizon),
        request
    )

    # 2. Extract Data
    sku_master = master.filter(
        (pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)
    ).sort("date")
    
    sku_features = fs_df.filter(
        (pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)
    ).sort("date")
    
    if len(sku_master) == 0 or len(sku_features) == 0:
        raise HTTPException(status_code=404, detail=f"SKU {payload.item_id} not found.")

    last_date = sku_master["date"].max()
    
    # Use pre-computed Feature Store row instead of engineer_features()
    base_X = sku_features.tail(1).select(feature_cols).to_pandas()
    
    # Cast categorical features for LightGBM
    for c in ["item_id", "store_id", "dept_id", "cat_id"]:
        if c in base_X.columns:
            base_X[c] = base_X[c].astype('category')
    
    # Get old price for price_change calculations
    old_price = float(sku_master["sell_price"].tail(1)[0]) if "sell_price" in sku_master.columns else 1.0
    
    # Initialize rolling buffer for recursive forecasting
    historical_sales = sku_master["units_sold"].to_list()
    rolling_buffer = list(historical_sales[-28:]) if len(historical_sales) >= 28 else list(historical_sales)
    
    scenario_preds = []
    scenario_low = []
    scenario_high = []
    current_date = last_date
    adjusted_days = []
    
    for i in range(payload.horizon):
        current_date += timedelta(days=1)
        X_day = base_X.copy()
        
        # Update calendar features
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
        
        # Update lag features from rolling buffer
        if "lag_7" in X_day.columns:
            X_day["lag_7"] = float(np.mean(rolling_buffer[-7:])) if len(rolling_buffer) >= 7 else float(np.mean(rolling_buffer))
        if "lag_14" in X_day.columns:
            X_day["lag_14"] = float(np.mean(rolling_buffer[-14:])) if len(rolling_buffer) >= 14 else float(np.mean(rolling_buffer))
        if "lag_28" in X_day.columns:
            X_day["lag_28"] = float(np.mean(rolling_buffer[-28:])) if len(rolling_buffer) >= 28 else float(np.mean(rolling_buffer))
        if "rolling_mean_7" in X_day.columns:
            X_day["rolling_mean_7"] = float(np.mean(rolling_buffer[-7:])) if len(rolling_buffer) >= 7 else float(np.mean(rolling_buffer))
        if "rolling_mean_28" in X_day.columns:
            X_day["rolling_mean_28"] = float(np.mean(rolling_buffer[-28:])) if len(rolling_buffer) >= 28 else float(np.mean(rolling_buffer))
        
        # Apply Scenario Overrides to feature matrix BEFORE prediction
        multiplier = 1.0
        for scenario in payload.scenarios:
            start_day = scenario.params.get("start_day", 0)
            end_day = scenario.params.get("end_day", payload.horizon - 1)
            
            if i < start_day or i > end_day:
                continue
                
            if scenario.type == "price_change":
                change_pct = scenario.params.get("change_pct", 0)
                new_price = scenario.params.get("new_price", None)
                
                if new_price is None:
                    new_price = old_price * (1.0 + change_pct / 100.0)
                
                # Modify price features directly in the feature matrix
                if "sell_price" in X_day.columns:
                    X_day["sell_price"] = new_price
                if "price_change_pct" in X_day.columns:
                    X_day["price_change_pct"] = change_pct / 100.0
                
                # Heuristic elasticity of -2.0
                delta = (new_price - old_price) / old_price
                multiplier *= (1.0 - delta * 2.0)
                adjusted_days.append(i)
                
            elif scenario.type == "promotion":
                multiplier *= 1.30
                adjusted_days.append(i)
                
            elif scenario.type == "extreme_weather":
                multiplier *= 0.70
                adjusted_days.append(i)

        # Predict with modified features
        pred = model.predict(X_day)[0] * multiplier
        pred = max(float(pred), 0.0)
        
        pred_l = model_low.predict(X_day)[0] * multiplier if model_low else pred * 0.8
        pred_h = model_high.predict(X_day)[0] * multiplier if model_high else pred * 1.2
        
        scenario_preds.append(pred)
        scenario_low.append(max(float(pred_l), 0.0))
        scenario_high.append(max(float(pred_h), 0.0))
        
        # Update rolling buffer
        rolling_buffer.append(pred)

    # 3. Calculate Differences
    baseline_predicted = baseline.predicted if baseline.predicted else [p.predicted for p in baseline.points]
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
