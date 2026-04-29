"""Cold-start endpoint router."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_feature_store, ensure_master_df
from backend.schemas import ColdStartRequest, ColdStartResponse
from src.ai_agents import DemandAgents


router = APIRouter(prefix="/cold-start", tags=["cold-start"])


_STATE_REGION = {
    "CA": "west",
    "TX": "south",
    "WI": "midwest",
}
_SEASONAL_CORE_CATEGORIES = {"FOODS", "HOBBIES", "HOUSEHOLD"}


def _build_category_month_index_map(source_df: pl.DataFrame) -> dict[tuple[str, int], float]:
    """Compute category-month seasonal indices from M5 history.

    seasonal_index = avg_sales_in_launch_month / avg_sales_across_all_months
    """
    if source_df is None or len(source_df) == 0:
        return {}

    cols = set(source_df.columns)
    if "cat_id" not in cols or "units_sold" not in cols:
        return {}

    if "month" in cols:
        month_expr = pl.col("month").cast(pl.Int32)
    elif "date" in cols:
        date_dtype = source_df.schema.get("date")
        if date_dtype in {pl.Date, pl.Datetime}:
            month_expr = pl.col("date").dt.month().cast(pl.Int32)
        else:
            month_expr = (
                pl.col("date")
                .cast(pl.Utf8)
                .str.strptime(pl.Date, strict=False)
                .dt.month()
                .cast(pl.Int32)
            )
    else:
        return {}

    with_month = source_df.with_columns(month_expr.alias("_month"))
    per_month = (
        with_month
        .filter(pl.col("cat_id").is_not_null() & pl.col("_month").is_not_null())
        .group_by(["cat_id", "_month"])
        .agg(pl.col("units_sold").mean().alias("avg_sales_in_month"))
    )
    per_category = (
        with_month
        .filter(pl.col("cat_id").is_not_null())
        .group_by("cat_id")
        .agg(pl.col("units_sold").mean().alias("avg_sales_all_months"))
    )

    seasonal_df = (
        per_month
        .join(per_category, on="cat_id", how="left")
        .with_columns(
            pl.when(pl.col("avg_sales_all_months") > 0)
            .then(pl.col("avg_sales_in_month") / pl.col("avg_sales_all_months"))
            .otherwise(1.0)
            .alias("seasonal_index")
        )
        .select(["cat_id", "_month", "seasonal_index"])
    )

    out: dict[tuple[str, int], float] = {}
    for row in seasonal_df.to_dicts():
        cat = str(row.get("cat_id") or "").upper()
        month = int(row.get("_month") or 0)
        idx = float(row.get("seasonal_index") or 1.0)
        if not cat or month < 1 or month > 12:
            continue
        if not pd.notna(idx) or idx <= 0:
            continue
        out[(cat, month)] = idx

    return out


def _build_raw_long_category_month_index_map(data_dir: str) -> dict[tuple[str, int], float]:
    """Build category-month seasonal indices from uncapped M5 long history."""
    if not data_dir:
        return {}

    base = Path(data_dir).expanduser().resolve()
    long_path = base / "sales_long_tmp.csv"
    calendar_path = base / "calendar.csv"
    if not long_path.exists() or not calendar_path.exists():
        return {}

    try:
        sales_lf = pl.scan_csv(str(long_path))
        sales_cols = set(sales_lf.collect_schema().names())
        sales_col = "units_sold" if "units_sold" in sales_cols else "sales" if "sales" in sales_cols else None
        if sales_col is None or "cat_id" not in sales_cols or "d" not in sales_cols:
            return {}

        calendar_lf = (
            pl.scan_csv(str(calendar_path))
            .with_columns(
                pl.col("date")
                .cast(pl.Utf8)
                .str.strptime(pl.Date, strict=False)
                .dt.month()
                .cast(pl.Int32)
                .alias("_month")
            )
            .select(["d", "_month"])
        )

        joined = sales_lf.select(["cat_id", "d", sales_col]).join(calendar_lf, on="d", how="left")
        per_month = (
            joined
            .group_by(["cat_id", "_month"])
            .agg(pl.col(sales_col).mean().alias("avg_sales_in_month"))
        )
        per_category = joined.group_by("cat_id").agg(pl.col(sales_col).mean().alias("avg_sales_all_months"))

        seasonal_df = (
            per_month
            .join(per_category, on="cat_id", how="left")
            .with_columns(
                pl.when(pl.col("avg_sales_all_months") > 0)
                .then(pl.col("avg_sales_in_month") / pl.col("avg_sales_all_months"))
                .otherwise(1.0)
                .alias("seasonal_index")
            )
            .select(["cat_id", "_month", "seasonal_index"])
            .collect(engine="streaming")
        )

        out: dict[tuple[str, int], float] = {}
        for row in seasonal_df.to_dicts():
            cat = str(row.get("cat_id") or "").upper()
            month = int(row.get("_month") or 0)
            idx = float(row.get("seasonal_index") or 1.0)
            if not cat or month < 1 or month > 12:
                continue
            if not pd.notna(idx) or idx <= 0:
                continue
            out[(cat, month)] = idx
        return out
    except Exception:
        return {}


def _has_full_core_month_coverage(index_map: dict[tuple[str, int], float]) -> bool:
    if not index_map:
        return False

    for cat in _SEASONAL_CORE_CATEGORIES:
        months = {month for (cat_id, month), _ in index_map.items() if cat_id == cat}
        if len(months) < 12:
            return False
    return True


def _lookup_seasonal_index(index_map: dict[tuple[str, int], float], category: str, month: int) -> float:
    idx = float(index_map.get(((category or "").upper(), int(month)), 1.0))
    if not pd.notna(idx) or idx <= 0:
        return 1.0
    return idx


def _build_seasonal_index_sentence(category: str, month: int, seasonal_index: float) -> str:
    month_name = date(2000, int(month), 1).strftime("%B")
    category_label = (category or "Category").strip().title()
    category_key = (category or "").strip().upper()
    delta_pct = (float(seasonal_index) - 1.0) * 100.0

    hobbies_note = ""
    if category_key == "HOBBIES" and int(month) in {11, 12} and float(seasonal_index) < 1.0:
        hobbies_note = (
            " Note: In the M5 dataset, Walmart's Hobbies category reflects everyday hobby supplies "
            "rather than seasonal gifts - the pre-Christmas gift spike appears in other categories."
        )

    if abs(delta_pct) < 1.0:
        return (
            f"{category_label} demand in {month_name} runs approximately in line with the annual average "
            f"based on M5 historical data (seasonal index {seasonal_index:.2f}) - "
            f"your initial order quantity should reflect this baseline."
            f"{hobbies_note}"
        )

    direction = "above" if delta_pct > 0 else "below"
    action = "uplift" if delta_pct > 0 else "softness"
    return (
        f"{category_label} demand in {month_name} runs approximately {abs(delta_pct):.1f}% {direction} "
        f"the annual average based on M5 historical data (seasonal index {seasonal_index:.2f}) - "
        f"your initial order quantity should reflect this {action}."
        f"{hobbies_note}"
    )


@router.post("", response_model=ColdStartResponse)
@router.post("/", response_model=ColdStartResponse)
async def cold_start_endpoint(payload: ColdStartRequest, request: Request) -> ColdStartResponse:
    """Estimate demand for a new SKU with similar-product priors."""
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    if master is None:
        raise HTTPException(status_code=500, detail="Master dataframe not loaded.")

    attrs = payload.product_attributes or {}
    launch_date_raw = (
        payload.launch_date
        or payload.target_start_date
        or attrs.get("launch_date")
        or attrs.get("target_start_date")
    )
    if isinstance(launch_date_raw, date):
        launch_date = launch_date_raw
    elif launch_date_raw:
        try:
            launch_date = pd.to_datetime(str(launch_date_raw)).date()
        except Exception:
            launch_date = date.today()
    else:
        launch_date = date.today()

    launch_month = int(launch_date.month)
    launch_week_of_year = int(launch_date.isocalendar()[1])
    launch_quarter = int(((launch_month - 1) // 3) + 1)
    launch_is_weekend = 0

    context = request.app.state.context
    seasonal_index_source = "feature_store"
    seasonal_index_map = context.get("cold_start_category_month_indices")
    if not seasonal_index_map:
        seasonal_source = fs_df if fs_df is not None and len(fs_df) > 0 else master
        seasonal_index_map = _build_category_month_index_map(seasonal_source)
        context["cold_start_category_month_indices"] = seasonal_index_map

    if not _has_full_core_month_coverage(seasonal_index_map):
        long_history_map = context.get("cold_start_category_month_indices_long")
        if not long_history_map:
            long_history_map = _build_raw_long_category_month_index_map(str(context.get("data_dir") or ""))
            if long_history_map:
                context["cold_start_category_month_indices_long"] = long_history_map

        if long_history_map:
            seasonal_index_map = long_history_map
            seasonal_index_source = "m5_raw_long"

    # 1. Prepare catalog for fallback matching
    master_pd = master.to_pandas().copy()
    master_pd["date"] = pd.to_datetime(master_pd["date"])
    master_pd["month"] = master_pd["date"].dt.month.astype(int)
    master_pd["week_of_year"] = master_pd["date"].dt.isocalendar().week.astype(int)
    master_pd["quarter"] = master_pd["date"].dt.quarter.astype(int)
    master_pd["is_weekend"] = (master_pd["date"].dt.weekday >= 5).astype(int)

    catalog = (
        master_pd
        .groupby(["item_id", "cat_id", "dept_id", "store_id", "state_id"], as_index=False)
        .agg(
            avg_weekly_sales=("units_sold", "mean"), 
            std_weekly_sales=("units_sold", "std"), 
            sell_price=("sell_price", "mean")
        )
        .fillna(0.0)
    )

    month_profile = (
        master_pd[master_pd["month"] == launch_month]
        .groupby(["item_id", "store_id"], as_index=False)
        .agg(launch_month_sales=("units_sold", "mean"))
    )
    week_profile = (
        master_pd[master_pd["week_of_year"] == launch_week_of_year]
        .groupby(["item_id", "store_id"], as_index=False)
        .agg(launch_week_sales=("units_sold", "mean"))
    )
    quarter_profile = (
        master_pd[master_pd["quarter"] == launch_quarter]
        .groupby(["item_id", "store_id"], as_index=False)
        .agg(launch_quarter_sales=("units_sold", "mean"))
    )
    weekend_profile = (
        master_pd[master_pd["is_weekend"] == launch_is_weekend]
        .groupby(["item_id", "store_id"], as_index=False)
        .agg(launch_weekpart_sales=("units_sold", "mean"))
    )

    catalog = catalog.merge(month_profile, on=["item_id", "store_id"], how="left")
    catalog = catalog.merge(week_profile, on=["item_id", "store_id"], how="left")
    catalog = catalog.merge(quarter_profile, on=["item_id", "store_id"], how="left")
    catalog = catalog.merge(weekend_profile, on=["item_id", "store_id"], how="left")
    for col in ["launch_month_sales", "launch_week_sales", "launch_quarter_sales", "launch_weekpart_sales"]:
        catalog[col] = catalog[col].fillna(catalog["avg_weekly_sales"])

    catalog["month_factor"] = (catalog["launch_month_sales"] / (catalog["avg_weekly_sales"] + 0.01)).clip(0.5, 1.5)
    catalog["week_factor"] = (catalog["launch_week_sales"] / (catalog["avg_weekly_sales"] + 0.01)).clip(0.5, 1.5)
    catalog["quarter_factor"] = (catalog["launch_quarter_sales"] / (catalog["avg_weekly_sales"] + 0.01)).clip(0.5, 1.5)
    catalog["weekpart_factor"] = (catalog["launch_weekpart_sales"] / (catalog["avg_weekly_sales"] + 0.01)).clip(0.5, 1.5)
    catalog["seasonality_factor"] = (
        catalog["month_factor"] * 0.40
        + catalog["week_factor"] * 0.25
        + catalog["quarter_factor"] * 0.25
        + catalog["weekpart_factor"] * 0.10
    )

    catalog["region"] = catalog["state_id"].map(_STATE_REGION).fillna("other")
    
    # Add price tier for matching
    catalog["price_tier"] = pd.qcut(
        catalog["sell_price"].rank(method="first"), 
        q=4, 
        labels=["low", "mid", "high", "premium"]
    )

    # 2. Extract attributes — support BOTH top-level fields AND product_attributes dict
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
        "launch_date": launch_date.isoformat(),
        "month": launch_month,
        "week_of_year": launch_week_of_year,
        "quarter": launch_quarter,
        "is_weekend": launch_is_weekend,
    }

    seasonal_index = _lookup_seasonal_index(seasonal_index_map, category, launch_month)
    season_sentence = _build_seasonal_index_sentence(category, launch_month, seasonal_index)
    query_attr["seasonal_index"] = seasonal_index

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
    max_price_gap = float(candidates["price_gap"].max()) if len(candidates) > 0 else 0.0
    candidates["price_similarity"] = 1.0 - (candidates["price_gap"] / (max_price_gap + 0.01))
    season_min = float(candidates["seasonality_factor"].min()) if len(candidates) > 0 else 0.0
    season_max = float(candidates["seasonality_factor"].max()) if len(candidates) > 0 else 1.0
    candidates["seasonality_fit"] = (candidates["seasonality_factor"] - season_min) / ((season_max - season_min) + 0.01)

    candidates["similarity"] = (
        candidates["dept_match"] * 0.45
        + candidates["price_similarity"] * 0.35
        + candidates["seasonality_fit"] * 0.20
    )
    candidates = candidates.sort_values(["similarity", "avg_weekly_sales"], ascending=[False, False])
    similar = candidates.head(5).copy()

    base_mean = float(candidates["avg_weekly_sales"].median())
    base_std = float(max(candidates["std_weekly_sales"].median(), 0.5))

    adjusted_mean = base_mean * seasonal_index
    high = adjusted_mean + (1.96 * base_std * tier_multiplier)
    low = max(adjusted_mean - (1.96 * base_std * tier_multiplier), 0.0)

    bootstrap = {
        "week1_forecast": round(adjusted_mean, 2),
        "week2_forecast": round(adjusted_mean * 1.03, 2),
        "week3_forecast": round(adjusted_mean * 0.99, 2),
        "week4_forecast": round(adjusted_mean * 1.01, 2),
        "confidence_low": round(low, 2),
        "confidence_high": round(high, 2),
    }

    # 4. AI Agent Explanation
    try:
        agents = DemandAgents()
        ai_explanation = agents.cold_start_agent(
            attributes=query_attr,
            similar_skus=similar[["item_id", "avg_weekly_sales", "dept_id", "state_id", "seasonality_factor"]].to_dict(orient="records"),
            question=f"Estimate expected launch demand and explain the key factors. {season_sentence}",
        )
    except Exception as e:
        ai_explanation = f"AI explanation unavailable: {str(e)}"

    if season_sentence not in ai_explanation:
        ai_explanation = f"{ai_explanation.strip()}\n\n{season_sentence}"

    return ColdStartResponse(
        week1_forecast=bootstrap["week1_forecast"],
        week2_forecast=bootstrap["week2_forecast"],
        week3_forecast=bootstrap["week3_forecast"],
        week4_forecast=bootstrap["week4_forecast"],
        confidence_low=bootstrap["confidence_low"],
        confidence_high=bootstrap["confidence_high"],
        similar_skus=similar[["item_id", "cat_id", "dept_id", "similarity"]].rename(columns={"similarity": "similarity_score"}).to_dict(orient="records"),
        ai_explanation=ai_explanation,
        method=f"{tier}_bootstrap_m5_monthly_index",
        seasonal_index=round(float(seasonal_index), 4),
        seasonal_index_source=seasonal_index_source,
        base_estimate=round(float(base_mean), 2),
        estimate=bootstrap["week1_forecast"],
        confidence_range=[bootstrap["confidence_low"], bootstrap["confidence_high"]],
        explanation=ai_explanation
    )
