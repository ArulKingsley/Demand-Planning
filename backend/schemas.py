"""Pydantic schemas for backend API contracts. 
Dual-schema support to maintain backward compatibility with legacy frontend while satisfying new Step 4 spec.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Request payload for forecast endpoint."""
    item_id: str = Field(..., description="M5 item identifier")
    store_id: str = Field(..., description="M5 store identifier")
    horizon: int = Field(default=28, ge=1, le=56)


class ForecastPoint(BaseModel):
    """Point forecast record for one date."""
    date: date
    predicted: float
    lower_bound: float
    upper_bound: float


class ForecastResponse(BaseModel):
    """Forecast endpoint response. (Dual-schema)"""
    item_id: str
    store_id: str
    horizon: int = 28
    
    # 1. Legacy support (Existing frontend expects these)
    points: list[ForecastPoint] = []
    feature_importances: dict[str, float] = {}
    
    # 2. Step 4 Spec (New flat structure)
    dates: list[str] = []
    predicted: list[float] = []
    upper_bound: list[float] = []
    lower_bound: list[float] = []
    trend: list[float] = []
    seasonal: list[float] = []
    last_known_date: str = ""
    last_known_sales: float = 0.0
    model_used: str = "lgbm+prophet"
    # Training-set WRMSSE proxy from metadata (model quality); not interval calibration.
    wrmsse_score: float = 0.0
    # Share of last-28d actuals falling inside per-day forecast bounds (calibration proxy).
    calibration_coverage: float = Field(
        0.0,
        description="Interval sharpness score (0-1): narrower predicted bands vs point forecast score higher",
    )

    # Additive insights for richer Demand Forecast tab.
    last_28_actual_dates: list[str] = []
    last_28_actual: list[float] = []
    trend_vs_last_period_pct: float | Literal["insufficient_history"] | None = None
    seasonality_context: str = ""
    seasonality_index: float = 1.0
    seasonality_index_source: str = ""
    seasonality_category: str = ""
    seasonality_month: int = 0


class ForecastOptionsItem(BaseModel):
    """Supported store options for one item in the forecast UI."""
    item_id: str
    stores: list[str]


class ForecastOptionsResponse(BaseModel):
    """Supported item-store combinations for forecast dropdowns."""
    items: list[ForecastOptionsItem]


class InventoryAlert(BaseModel):
    """Inventory risk alert for a SKU-store pair with optimization metrics."""
    item_id: str
    store_id: str
    current_stock: float
    expected_demand: float
    risk_type: Literal["stockout", "overstock", "healthy"]
    severity: float
    last_sale_date: str
    category: str
    department: str
    
    # Optimization Metrics
    reorder_point: float = 0.0
    safety_stock: float = 0.0
    recommended_order_quantity: float = 0.0
    days_of_stock_remaining: int = 0


class InventoryAlertsResponse(BaseModel):
    """Batch inventory alert response."""
    alerts: list[InventoryAlert]
    # Extra fields for new dashboard
    total_stockout_risk: int = 0
    total_overstock_risk: int = 0
    generated_at: str = ""


class ColdStartRequest(BaseModel):
    """Request payload for cold-start forecasting."""
    item_id: str | None = None # Support old payload if needed
    category: str | None = None
    department: str | None = None
    store_id: str | None = None
    state: str | None = None
    price: float | None = None
    description: str | None = None
    product_attributes: dict[str, Any] | None = None # Support old attribute dict
    launch_date: date | None = None
    target_start_date: date | None = None


class ColdStartResponse(BaseModel):
    """Response payload for cold-start endpoint."""
    # 1. Step 4 Spec
    week1_forecast: float = 0.0
    week2_forecast: float = 0.0
    week3_forecast: float = 0.0
    week4_forecast: float = 0.0
    confidence_low: float = 0.0
    confidence_high: float = 0.0
    similar_skus: list[dict[str, Any]] = []
    ai_explanation: str = ""
    method: str = "similarity_bootstrap"
    seasonal_index: float = 1.0
    seasonal_index_source: str = "feature_store"
    base_estimate: float = 0.0
    
    # 2. Legacy Support
    estimate: float = 0.0
    confidence_range: list[float] = []
    explanation: str = ""


class DriverItem(BaseModel):
    """Feature importance contribution item."""
    feature: str
    value: float = 0.0 # Legacy support
    shap_value: float = 0.0
    direction: Literal["positive", "negative"] = "positive"


class DriversResponse(BaseModel):
    """Top demand-driver response for selected SKU."""
    item_id: str
    store_id: str = ""
    drivers: list[DriverItem]


class AgentChatRequest(BaseModel):
    """Free-text query request for AI agent router."""
    message: str | None = None
    question: str | None = None # Legacy support
    item_id: str | None = None
    store_id: str | None = None
    session_id: str | None = None
    active_intent: str | None = None
    history: list[dict[str, str]] = []


class AgentChatResponse(BaseModel):
    """AI agent routed response."""
    response: str = ""
    agent_used: str = ""
    sources: list[str] = []
    
    # Legacy Support
    agent: str = ""
    answer: str = ""
    resolved_intent: str = ""


# Dashboard / Executive Summary Support
class SummaryItem(BaseModel):
    """Item for summary lists (winners, blockers)."""
    item_id: str
    predicted_sales: float
    trend: str  # e.g. "up", "down"


class CategoryMonthComparison(BaseModel):
    """Month-over-month category sales comparison."""
    cat_id: str
    this_month_units: float
    last_month_units: float


class ExecutiveSummaryResponse(BaseModel):
    """TL;DR dashboard response. (Backward compatible)"""
    total_predicted_units: float
    winners: list[SummaryItem]
    risk_count: int
    category_distribution: dict[str, float]
    update_date: str
    this_month_label: str = ""
    last_month_label: str = ""
    monthly_category_comparison: list[CategoryMonthComparison] = []


# New Dashboard / Command Center Schemas (as previously defined)
class HeroProduct(BaseModel):
    item_id: str
    store_id: str
    category: str
    growth_pct: float
    forecast_mean: float
    historical_mean: float
    label: str

class SellMoreItem(BaseModel):
    item_id: str
    store_id: str
    growth_pct: float
    current_stock: float
    forecast_mean: float
    reason: str

class DoNotStockItem(BaseModel):
    item_id: str
    store_id: str
    decline_pct: float
    current_stock: float
    forecast_mean: float
    reason: str

class StockUpItem(BaseModel):
    item_id: str
    store_id: str
    days_of_stock_remaining: int
    forecast_mean: float
    current_stock: float
    reason: str

class TopDriver(BaseModel):
    feature: str
    direction: str
    impact: str
    explanation: str

class PortfolioStats(BaseModel):
    total_skus: int
    stockout_risk_count: int
    overstock_risk_count: int
    healthy_count: int
    drifting_count: int = 0

class DashboardSummaryResponse(BaseModel):
    generated_at: str
    health_score: int
    ai_briefing: str
    hero_product: HeroProduct
    sell_more: list[SellMoreItem]
    do_not_stock: list[DoNotStockItem]
    stock_up: list[StockUpItem]
    top_driver_today: TopDriver
    portfolio_stats: PortfolioStats
    
    # Legacy Support (if aliased)
    update_date: str = ""
    total_predicted_units: float = 0.0
    risk_count: int = 0
    winners: list[SummaryItem] = []
    category_distribution: dict[str, float] = {}


# What-If Schemas
class ScenarioOverride(BaseModel):
    type: Literal["price_change", "promotion", "competitor_launch", "extreme_weather"]
    params: dict[str, Any]

class WhatIfRequest(BaseModel):
    item_id: str | None = None
    cat_id: str | None = None
    store_id: str
    horizon: int = 28
    scenarios: list[ScenarioOverride]

class WhatIfForecast(BaseModel):
    predicted: list[float]
    upper_bound: list[float]
    lower_bound: list[float]
    externally_adjusted_days: list[int] = []

class WhatIfResponse(BaseModel):
    item_id: str | None = None
    cat_id: str | None = None
    store_id: str
    dates: list[str]
    baseline: Any # ForecastResponse-like
    scenario: WhatIfForecast
    difference: list[float]
    total_demand_change_pct: float
    total_baseline_units: float
    total_scenario_units: float
    scenarios_applied: list[str]
    ai_explanation: str
    recommendation: str
    optimal_price: float = 0.0
    elasticity_score: float = 0.0
