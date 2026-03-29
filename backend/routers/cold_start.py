"""Cold-start endpoint router."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df
from backend.schemas import ColdStartRequest, ColdStartResponse
from src.ai_agents import DemandAgents


router = APIRouter(prefix="/cold-start", tags=["cold-start"])


_STATE_REGION = {
    "CA": "west",
    "TX": "south",
    "WI": "midwest",
}


@router.post("", response_model=ColdStartResponse)
@router.post("/", response_model=ColdStartResponse)
async def cold_start_endpoint(payload: ColdStartRequest, request: Request) -> ColdStartResponse:
    """Estimate demand for a new SKU with similar-product priors."""
    master = ensure_master_df(request)
    if master is None:
        raise HTTPException(status_code=500, detail="Master dataframe not loaded.")

    # 1. Prepare catalog for fallback matching
    catalog = (
        master.to_pandas()
        .groupby(["item_id", "cat_id", "dept_id", "store_id", "state_id"], as_index=False)
        .agg(
            avg_weekly_sales=("units_sold", "mean"), 
            std_weekly_sales=("units_sold", "std"), 
            sell_price=("sell_price", "mean")
        )
        .fillna(0.0)
    )
    catalog["region"] = catalog["state_id"].map(_STATE_REGION).fillna("other")
    
    # Add price tier for matching
    catalog["price_tier"] = pd.qcut(
        catalog["sell_price"].rank(method="first"), 
        q=4, 
        labels=["low", "mid", "high", "premium"]
    )

    # 2. Extract attributes — support BOTH top-level fields AND product_attributes dict
    attrs = payload.product_attributes or {}
    category = payload.category or attrs.get("cat_id") or attrs.get("category") or "FOODS"
    department = payload.department or attrs.get("dept_id") or attrs.get("department") or "FOODS_1"
    store_id = payload.store_id or attrs.get("store_id") or "CA_1"
    state = payload.state or attrs.get("state_id") or attrs.get("state") or "CA"
    price_tier = attrs.get("price_tier") or "mid"
    
    # Default price from catalog median if not provided
    price = payload.price or attrs.get("price") or attrs.get("sell_price")
    if price is None:
        price = float(catalog["sell_price"].median())
    price = float(price)

    # 3. Match attributes
    query_attr = {
        "cat_id": category,
        "dept_id": department,
        "store_id": store_id,
        "state_id": state,
        "sell_price": price,
        "price_tier": price_tier,
    }

    query_region = _STATE_REGION.get(state, "other")
    tier = "state_category"
    tier_multiplier = 1.15
    candidates = catalog[(catalog["state_id"] == state) & (catalog["cat_id"] == category)].copy()

    if candidates.empty:
        tier = "region_category"
        tier_multiplier = 1.40
        candidates = catalog[(catalog["region"] == query_region) & (catalog["cat_id"] == category)].copy()

    if candidates.empty:
        tier = "category_median"
        tier_multiplier = 1.75
        candidates = catalog[catalog["cat_id"] == category].copy()

    if candidates.empty:
        candidates = catalog.copy()

    # Closest products by price and department preference
    candidates["dept_match"] = (candidates["dept_id"] == department).astype(int)
    candidates["price_gap"] = (candidates["sell_price"] - price).abs()
    candidates = candidates.sort_values(["dept_match", "price_gap", "avg_weekly_sales"], ascending=[False, True, False])
    similar = candidates.head(5).copy()
    
    # Calculate similarity score (0-1, higher is more similar)
    similar["similarity"] = (
        similar["dept_match"] * 0.5 +  # 50% weight on department match
        (1.0 - (similar["price_gap"] / (similar["price_gap"].max() + 0.01))) * 0.5  # 50% weight on price proximity
    )

    base_mean = float(candidates["avg_weekly_sales"].median())
    base_std = float(max(candidates["std_weekly_sales"].median(), 0.5))
    low = max(base_mean - (1.96 * base_std * tier_multiplier), 0.0)
    high = base_mean + (1.96 * base_std * tier_multiplier)

    bootstrap = {
        "week1_forecast": round(base_mean, 2),
        "week2_forecast": round(base_mean * 1.03, 2),
        "week3_forecast": round(base_mean * 0.99, 2),
        "week4_forecast": round(base_mean * 1.01, 2),
        "confidence_low": round(low, 2),
        "confidence_high": round(high, 2),
    }

    # 4. AI Agent Explanation
    try:
        agents = DemandAgents()
        ai_explanation = agents.cold_start_agent(
            attributes=query_attr,
            similar_skus=similar[["item_id", "avg_weekly_sales", "dept_id", "state_id"]].to_dict(orient="records"),
            question="Estimate expected launch demand and explain the key factors.",
        )
    except Exception as e:
        ai_explanation = f"AI explanation unavailable: {str(e)}"

    return ColdStartResponse(
        week1_forecast=bootstrap["week1_forecast"],
        week2_forecast=bootstrap["week2_forecast"],
        week3_forecast=bootstrap["week3_forecast"],
        week4_forecast=bootstrap["week4_forecast"],
        confidence_low=bootstrap["confidence_low"],
        confidence_high=bootstrap["confidence_high"],
        similar_skus=similar[["item_id", "cat_id", "dept_id", "similarity"]].rename(columns={"similarity": "similarity_score"}).to_dict(orient="records"),
        ai_explanation=ai_explanation,
        method=f"{tier}_bootstrap",
        estimate=bootstrap["week1_forecast"],
        confidence_range=[bootstrap["confidence_low"], bootstrap["confidence_high"]],
        explanation=ai_explanation
    )
