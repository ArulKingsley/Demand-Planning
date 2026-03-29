"""Dashboard / Command Center router logic."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import polars as pl
import pandas as pd
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_feature_store, ensure_master_df
from backend.schemas import (
    DashboardSummaryResponse, HeroProduct, SellMoreItem, 
    DoNotStockItem, StockUpItem, TopDriver, PortfolioStats,
    CategoryMonthComparison, ExecutiveSummaryResponse, SummaryItem
)
from src.ai_agents import LLMClient


router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/metrics", response_model=DashboardSummaryResponse)
async def get_dashboard_metrics(request: Request) -> DashboardSummaryResponse:
    """Calculate Command Center metrics for the supply chain manager."""
    master = ensure_master_df(request)
    context = request.app.state.context

    if master is None:
        raise HTTPException(status_code=500, detail="System initializing or models missing.")

    # 1. Scoped data (latest snapshot for CA_1)
    latest_df = master.filter(pl.col("store_id") == "CA_1").sort("date")
    
    # 2. Portfolio Stats & Health Score
    total_skus = latest_df["item_id"].n_unique()

    # Demand drift: last 7d vs prior 7d mean differs by >15%
    drift_df = (
        latest_df.sort("date")
        .group_by("item_id")
        .agg([
            pl.col("units_sold").tail(7).mean().alias("last7"),
            pl.col("units_sold").tail(14).head(7).mean().alias("prev7"),
        ])
        .with_columns(pl.col("prev7").fill_null(pl.col("last7")))
        .with_columns(
            rel_change=(pl.col("last7") - pl.col("prev7")) / (pl.col("prev7").abs() + 0.01)
        )
    )
    drifting_count = len(drift_df.filter(pl.col("rel_change").abs() > 0.15))
    
    agg = latest_df.group_by("item_id").agg([
        pl.col("units_sold").tail(7).mean().alias("current_stock"),
        pl.col("units_sold").tail(28).mean().alias("forecast_mean"),
        pl.col("cat_id").first().alias("category")
    ]).fill_null(0.0)
    
    stockout_risks = agg.filter(pl.col("current_stock") < pl.col("forecast_mean") * 0.2)
    overstock_risks = agg.filter(pl.col("current_stock") > pl.col("forecast_mean") * 2.5)
    
    stockout_count = len(stockout_risks)
    overstock_count = len(overstock_risks)
    healthy_count = total_skus - stockout_count - overstock_count
    
    # Health score based on proportion of healthy SKUs
    metadata = context.get("training_metadata") or {}
    wrmsse = metadata.get("wrmsse_score", 0.5) if isinstance(metadata, dict) else 0.5
    health_score = max(min(int(100 * (1.0 - wrmsse) * (healthy_count / max(total_skus, 1))), 95), 20)
    
    # 3. Hero Product
    agg = agg.with_columns(
        growth_pct=((pl.col("forecast_mean") / (pl.col("current_stock") + 0.1)) - 1.0)
    ).sort("growth_pct", descending=True)
    
    hero_row = agg.head(1).to_dicts()[0]
    hero = HeroProduct(
        item_id=hero_row["item_id"],
        store_id="CA_1",
        category=hero_row["category"],
        growth_pct=float(hero_row["growth_pct"]),
        forecast_mean=float(hero_row["forecast_mean"]),
        historical_mean=float(hero_row["current_stock"]),
        label="High Demand Spike Detected"
    )
    
    # 4. Sell More (growth > 5%)
    sell_more_df = agg.filter(pl.col("growth_pct") > 0.05).sort("growth_pct", descending=True).head(5).to_dicts()
    sell_more = [
        SellMoreItem(
            item_id=r["item_id"], store_id="CA_1",
            growth_pct=float(r["growth_pct"]),
            current_stock=float(r["current_stock"]),
            forecast_mean=float(r["forecast_mean"]),
            reason=f"Demand growing {float(r['growth_pct'])*100:.0f}% vs recent stock levels"
        ) for r in sell_more_df
    ]
    
    # 5. Do Not Stock (declining > 5%)
    do_not_stock_df = agg.filter(pl.col("growth_pct") < -0.05).sort("growth_pct").head(5).to_dicts()
    do_not_stock = [
        DoNotStockItem(
            item_id=r["item_id"], store_id="CA_1",
            decline_pct=abs(float(r["growth_pct"])),
            current_stock=float(r["current_stock"]),
            forecast_mean=float(r["forecast_mean"]),
            reason=f"Demand declining {abs(float(r['growth_pct']))*100:.0f}% — reduce inventory"
        ) for r in do_not_stock_df
    ]
    
    # 6. Stock Up (low current stock relative to forecast)
    stock_up_df = agg.filter(
        (pl.col("current_stock") < pl.col("forecast_mean") * 0.5) & (pl.col("forecast_mean") > 0.5)
    ).sort("forecast_mean", descending=True).head(5).to_dicts()
    stock_up = [
        StockUpItem(
            item_id=r["item_id"], store_id="CA_1",
            days_of_stock_remaining=max(int(r["current_stock"] / max(r["forecast_mean"] / 7, 0.01)), 0),
            forecast_mean=float(r["forecast_mean"]),
            current_stock=float(r["current_stock"]),
            reason=f"Only ~{max(int(r['current_stock'] / max(r['forecast_mean'] / 7, 0.01)), 0)} days of stock remaining"
        ) for r in stock_up_df
    ]

    # 7. Top Driver from model feature importances
    feature_cols = context.get("feature_columns", [])
    model = context.get("lgbm_median")
    top_feature = "lag_7"
    if model and hasattr(model, "feature_importances_") and feature_cols:
        importances = model.feature_importances_
        if len(importances) == len(feature_cols):
            top_idx = int(importances.argmax())
            top_feature = feature_cols[top_idx]
    
    # 8. AI Briefing
    try:
        llm = LLMClient()
        briefing_prompt = (
            f"Provide a supply chain briefing. Health={health_score}/100, "
            f"{stockout_count} stockout risks, {overstock_count} overstock risks out of {total_skus} SKUs. "
            f"Hero product is {hero.item_id} with {hero.growth_pct*100:.0f}% growth. "
            f"Top demand driver today is {top_feature}."
        )
        ai_briefing = llm.complete(system="You are a supply chain analyst. Be concise and actionable.", user=briefing_prompt, max_tokens=150)
    except Exception as e:
        ai_briefing = (
            f"System Health: {health_score}/100. {stockout_count} products at stockout risk. "
            f"Hero product {hero.item_id} shows strong growth. Top driver: {top_feature}. "
            f"(AI briefing unavailable: {str(e)})"
        )
    
    return DashboardSummaryResponse(
        generated_at=datetime.now().isoformat(),
        health_score=health_score,
        ai_briefing=ai_briefing,
        hero_product=hero,
        sell_more=sell_more,
        do_not_stock=do_not_stock,
        stock_up=stock_up,
        top_driver_today=TopDriver(
            feature=top_feature, direction="positive", impact="High", 
            explanation=f"{top_feature} is the strongest demand signal in the current model."
        ),
        portfolio_stats=PortfolioStats(
            total_skus=total_skus,
            stockout_risk_count=stockout_count,
            overstock_risk_count=overstock_count,
            healthy_count=healthy_count,
            drifting_count=drifting_count
        )
    )


@router.get("/summary", response_model=ExecutiveSummaryResponse)
async def get_executive_summary_legacy(request: Request) -> ExecutiveSummaryResponse:
    """Legacy endpoint for ExecutiveDashboard.tsx."""
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    if master is None:
        raise HTTPException(status_code=500, detail="System initializing.")

    source_df = fs_df if fs_df is not None and len(fs_df) > 0 else master
    latest_df = source_df.filter(pl.col("store_id") == "CA_1").sort("date")
    last_date = latest_df["date"].max()
    if last_date is None:
        raise HTTPException(status_code=500, detail="No dated rows available for summary.")

    this_month_start = date(last_date.year, last_date.month, 1)
    last_month_end = this_month_start - timedelta(days=1)
    last_month_start = date(last_month_end.year, last_month_end.month, 1)
    
    agg = latest_df.group_by("item_id").agg([
        pl.col("units_sold").tail(7).mean().alias("current_stock"),
        pl.col("units_sold").tail(28).mean().alias("forecast_mean")
    ]).sort("forecast_mean", descending=True).head(10).to_dicts()
    
    winners = [
        SummaryItem(
            item_id=r["item_id"],
            predicted_sales=float(r["forecast_mean"] * 4),
            trend="up" if r["forecast_mean"] > r["current_stock"] else "down"
        ) for r in agg
    ]
    
    # Compute real category distribution
    cat_counts = latest_df.group_by("cat_id").agg(pl.len().alias("cnt"))
    total = cat_counts["cnt"].sum()
    cat_dist = {r["cat_id"]: round(float(r["cnt"] / total), 2) for r in cat_counts.to_dicts()}
    
    # Real risk count from inventory data
    all_agg = latest_df.group_by("item_id").agg([
        pl.col("units_sold").tail(7).mean().alias("cs"),
        pl.col("units_sold").tail(28).mean().alias("fm"),
    ]).fill_null(0.0)
    risk_count = len(all_agg.filter(pl.col("cs") < pl.col("fm") * 0.5))

    # Month-on-month category totals (this month vs previous month)
    this_month = (
        latest_df
        .filter(pl.col("date") >= this_month_start)
        .group_by("cat_id")
        .agg(pl.col("units_sold").sum().alias("this_month_units"))
    )
    last_month = (
        latest_df
        .filter((pl.col("date") >= last_month_start) & (pl.col("date") <= last_month_end))
        .group_by("cat_id")
        .agg(pl.col("units_sold").sum().alias("last_month_units"))
    )
    this_map = {
        str(r["cat_id"]): float(r.get("this_month_units", 0.0) or 0.0)
        for r in this_month.to_dicts()
        if r.get("cat_id") is not None
    }
    last_map = {
        str(r["cat_id"]): float(r.get("last_month_units", 0.0) or 0.0)
        for r in last_month.to_dicts()
        if r.get("cat_id") is not None
    }

    category_order = ["FOODS", "HOBBIES", "HOUSEHOLD"]
    monthly_category_comparison = [
        CategoryMonthComparison(
            cat_id=cat,
            this_month_units=this_map.get(cat, 0.0),
            last_month_units=last_map.get(cat, 0.0),
        )
        for cat in category_order
    ]

    return ExecutiveSummaryResponse(
        total_predicted_units=sum(w.predicted_sales for w in winners) * 5,
        winners=winners,
        risk_count=risk_count,
        category_distribution=cat_dist,
        update_date=last_date.strftime("%Y-%m-%d"),
        this_month_label=this_month_start.strftime("%b %Y"),
        last_month_label=last_month_start.strftime("%b %Y"),
        monthly_category_comparison=monthly_category_comparison,
    )
