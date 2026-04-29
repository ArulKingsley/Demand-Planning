"""Scenario Lab (What-If) router logic."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import polars as pl
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df, ensure_feature_store
from backend.routers.cold_start import (
    _build_category_month_index_map,
    _build_raw_long_category_month_index_map,
    _has_full_core_month_coverage,
    _lookup_seasonal_index,
)
from backend.routers.forecast import forecast_endpoint
from backend.schemas import ForecastRequest, WhatIfRequest, WhatIfResponse, WhatIfForecast


router = APIRouter(prefix="/what-if", tags=["what-if"])

_TOP_LEVEL_CATEGORIES = {"FOODS", "HOBBIES", "HOUSEHOLD"}
_CATEGORY_ELASTICITY_DEFAULTS = {
    "FOODS": -0.65,
    "HOBBIES": -1.25,
    "HOUSEHOLD": -0.8,
}
_MIN_ELASTICITY_SAMPLES = 25


def _coerce_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return out
    except Exception:
        pass
    return default


def _extract_top_level_category(item_id: str | None) -> str | None:
    if not item_id:
        return None
    category = item_id.split("_", 1)[0].strip().upper()
    return category if category in _TOP_LEVEL_CATEGORIES else None


def _compute_category_elasticity_map(source_df: pl.DataFrame, store_id: str | None = None) -> dict[str, float]:
    """Estimate per-category price elasticity from last-365-day category-day deltas.

    elasticity = % change in sales / % change in price
    """
    result: dict[str, float] = dict(_CATEGORY_ELASTICITY_DEFAULTS)
    if source_df is None or len(source_df) == 0:
        return result

    required_cols = {"cat_id", "item_id", "store_id", "date", "sell_price", "units_sold"}
    if not required_cols.issubset(set(source_df.columns)):
        return result

    max_date = source_df["date"].max()
    if max_date is None:
        return result
    cutoff_date = max_date - timedelta(days=365)

    recent = (
        source_df
        .select(["cat_id", "item_id", "store_id", "date", "sell_price", "units_sold"])
        .filter(
            pl.col("cat_id").is_in(list(_TOP_LEVEL_CATEGORIES))
            & (pl.col("date") >= cutoff_date)
        )
    )
    if store_id:
        recent = recent.filter(pl.col("store_id") == store_id)
    if len(recent) == 0:
        return result

    for cat_id in _TOP_LEVEL_CATEGORIES:
        cat_recent = recent.filter(pl.col("cat_id") == cat_id)
        if len(cat_recent) == 0:
            continue

        # Aggregate all items to category-day totals before deriving percent changes.
        daily = (
            cat_recent
            .group_by("date")
            .agg(
                pl.col("units_sold").sum().alias("units_sold"),
                (pl.col("sell_price") * pl.col("units_sold")).sum().alias("weighted_price_numerator"),
                pl.col("sell_price").mean().alias("mean_price"),
            )
            .with_columns(
                pl.when(pl.col("units_sold") > 0)
                .then(pl.col("weighted_price_numerator") / pl.col("units_sold"))
                .otherwise(pl.col("mean_price"))
                .alias("price")
            )
            .sort("date")
            .select(["date", "units_sold", "price"])
        )

        if len(daily) < (_MIN_ELASTICITY_SAMPLES + 1):
            continue

        changes = (
            daily
            .with_columns(
                pl.col("price").shift(1).alias("prev_price"),
                pl.col("units_sold").shift(1).alias("prev_units_sold"),
            )
            .filter(
                (pl.col("price") > 0)
                & (pl.col("prev_price") > 0)
                & (pl.col("units_sold") >= 0)
                & (pl.col("prev_units_sold") > 0)
            )
            .with_columns(
                ((pl.col("price") - pl.col("prev_price")) / pl.col("prev_price")).alias("price_change_pct"),
                ((pl.col("units_sold") - pl.col("prev_units_sold")) / pl.col("prev_units_sold")).alias("sales_change_pct"),
            )
            .filter(pl.col("price_change_pct").abs() >= 0.001)
        )

        if len(changes) < _MIN_ELASTICITY_SAMPLES:
            continue

        price_changes = np.array(changes["price_change_pct"].to_list(), dtype=float)
        sales_changes = np.array(changes["sales_change_pct"].to_list(), dtype=float)

        denom = float(np.sum(price_changes * price_changes))
        if denom <= 1e-9:
            continue

        coeff = float(np.sum(price_changes * sales_changes) / denom)
        coeff = min(coeff, -0.05)
        result[cat_id] = float(np.clip(coeff, -3.0, -0.05))

    return result


def _get_category_elasticity_map(
    context: dict,
    source_df: pl.DataFrame,
    store_id: str | None,
) -> dict[str, float]:
    cache_key = (store_id or "").strip().upper() or "__ALL__"
    cached_by_store = context.get("whatif_category_elasticity_map_by_store")
    if not isinstance(cached_by_store, dict):
        cached_by_store = {}

    cached = cached_by_store.get(cache_key)
    if isinstance(cached, dict) and all(cat in cached for cat in _TOP_LEVEL_CATEGORIES):
        return {cat: _coerce_float(cached.get(cat), _CATEGORY_ELASTICITY_DEFAULTS[cat]) for cat in _TOP_LEVEL_CATEGORIES}

    computed = _compute_category_elasticity_map(source_df, store_id=store_id)
    cached_by_store[cache_key] = dict(computed)
    context["whatif_category_elasticity_map_by_store"] = cached_by_store
    return computed


def _scenario_multiplier_for_day(
    scenarios: list,
    day_index: int,
    horizon: int,
    old_price: float,
    price_elasticity: float,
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
            change_pct = _coerce_float(scenario.params.get("change_pct", 0.0), 0.0)
            new_price = scenario.params.get("new_price")
            if new_price is None:
                new_price = old_price * (1.0 + change_pct / 100.0)
            else:
                new_price = _coerce_float(new_price, old_price)

            if old_price > 0:
                price_change_pct = (float(new_price) - old_price) / old_price
            else:
                price_change_pct = change_pct / 100.0

            price_multiplier = 1.0 + (price_elasticity * price_change_pct)
            multiplier *= max(price_multiplier, 0.0)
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
    context: dict,
    category_elasticity_map: dict[str, float],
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
    category_elasticity = float(
        category_elasticity_map.get(cat_id, _CATEGORY_ELASTICITY_DEFAULTS.get(cat_id, -1.0))
    )

    # Reuse Forecast/Cold-start month-season index so What-If preserves macro seasonality.
    seasonality_index_source = "feature_store"
    seasonal_index_map = context.get("cold_start_category_month_indices")
    if not seasonal_index_map:
        seasonal_index_map = _build_category_month_index_map(source_df)
        context["cold_start_category_month_indices"] = seasonal_index_map

    if not _has_full_core_month_coverage(seasonal_index_map):
        long_history_map = context.get("cold_start_category_month_indices_long")
        if not long_history_map:
            long_history_map = _build_raw_long_category_month_index_map(str(context.get("data_dir") or ""))
            if long_history_map:
                context["cold_start_category_month_indices_long"] = long_history_map
        if long_history_map:
            seasonal_index_map = long_history_map
            seasonality_index_source = "m5_raw_long"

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
        month_seasonality = _lookup_seasonal_index(seasonal_index_map, cat_id, day.month)
        base_pred = max(float(base * drift * month_seasonality), 0.0)

        baseline_pred.append(base_pred)
        baseline_low.append(max(base_pred * 0.82, 0.0))
        baseline_high.append(max(base_pred * 1.18, base_pred))

        multiplier, adjusted = _scenario_multiplier_for_day(
            payload.scenarios,
            i,
            payload.horizon,
            old_price,
            category_elasticity,
        )
        scenario_pred.append(max(base_pred * multiplier, 0.0))
        scenario_low.append(max(baseline_low[i] * multiplier, 0.0))
        scenario_high.append(max(baseline_high[i] * multiplier, scenario_pred[i]))
        if adjusted:
            adjusted_days.append(i)

    diffs = [s - b for s, b in zip(scenario_pred, baseline_pred)]
    total_base = sum(baseline_pred) if baseline_pred else 1.0
    total_scen = sum(scenario_pred)
    growth = ((total_scen / total_base) - 1.0) * 100 if total_base > 0 else 0.0

    from backend.runtime import find_optimal_price
    opt_price = find_optimal_price(
        old_price,
        float(np.mean(sales_series[-28:])) if sales_series else 0.0,
        category_elasticity,
    )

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
        f"Estimated elasticity: {category_elasticity:.2f}. "
        f"Seasonality source: {seasonality_index_source}. "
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
        elasticity_score=round(category_elasticity, 2),
    )


@router.post("", response_model=WhatIfResponse)
@router.post("/", response_model=WhatIfResponse)
async def what_if_endpoint(payload: WhatIfRequest, request: Request) -> WhatIfResponse:
    """Compare baseline forecast with a manually overridden scenario."""
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    context = request.app.state.context

    if master is None or fs_df is None:
        raise HTTPException(status_code=500, detail="System initializing or feature store missing.")

    elasticity_source_df = fs_df if fs_df is not None and len(fs_df) > 0 else master
    category_elasticity_map = _get_category_elasticity_map(context, elasticity_source_df, payload.store_id)

    requested_cat = (payload.cat_id or "").strip().upper()
    if not requested_cat and payload.item_id and payload.item_id.upper() in _TOP_LEVEL_CATEGORIES:
        requested_cat = payload.item_id.upper()

    if requested_cat:
        source_for_category = fs_df if fs_df is not None and len(fs_df) > 0 else master
        return _category_what_if(payload, requested_cat, source_for_category, context, category_elasticity_map)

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

    item_cat = None
    if len(sku_master) > 0 and "cat_id" in sku_master.columns:
        item_cat = str(sku_master["cat_id"].tail(1)[0] or "").upper()
    if (not item_cat) and len(sku_features) > 0 and "cat_id" in sku_features.columns:
        item_cat = str(sku_features["cat_id"].tail(1)[0] or "").upper()
    if not item_cat:
        item_cat = _extract_top_level_category(payload.item_id)

    elasticity = float(category_elasticity_map.get(item_cat or "", -1.0))

    if not historical_sales:
        historical_sales = [0.0]

    scenario_preds: list[float] = []
    scenario_low: list[float] = []
    scenario_high: list[float] = []
    adjusted_days: list[int] = []

    # Keep scenario outputs anchored to Forecast baseline so seasonal shape is preserved.
    for i in range(payload.horizon):
        base_pred = float(baseline_predicted[i]) if i < len(baseline_predicted) else float(baseline_predicted[-1])
        base_low = float(baseline_lower[i]) if i < len(baseline_lower) else base_pred * 0.8
        base_high = float(baseline_upper[i]) if i < len(baseline_upper) else base_pred * 1.2

        multiplier, adjusted = _scenario_multiplier_for_day(
            payload.scenarios,
            i,
            payload.horizon,
            old_price,
            elasticity,
        )
        pred = max(base_pred * multiplier, 0.0)

        scenario_preds.append(pred)
        scenario_low.append(max(base_low * multiplier, 0.0))
        scenario_high.append(max(base_high * multiplier, pred))
        if adjusted:
            adjusted_days.append(i)

    # 3. Calculate Differences
    diffs = [s - b for s, b in zip(scenario_preds, baseline_predicted)]
    total_base = sum(baseline_predicted) if baseline_predicted else 1.0
    total_scen = sum(scenario_preds)
    growth = ((total_scen / total_base) - 1.0) * 100 if total_base > 0 else 0.0

    # 4. Price Optimization (Level 3 Upgrade)
    from backend.runtime import find_optimal_price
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
        f"Category Price Elasticity ({item_cat or 'UNKNOWN'}): {elasticity:.2f}. "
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
