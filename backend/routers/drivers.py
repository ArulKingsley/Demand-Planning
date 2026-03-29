"""Demand driver endpoint router using SHAP values."""

from __future__ import annotations

import polars as pl
import pandas as pd
import shap
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df, ensure_feature_store, load_models
from backend.schemas import DriverItem, DriversResponse


router = APIRouter(prefix="/drivers", tags=["drivers"])


def _build_drivers_response(item_id: str, store_id: str, request: Request) -> DriversResponse:
    """Return top 10 feature drivers for a selected SKU using SHAP."""
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    context = request.app.state.context
    
    # Lazy-load models if needed
    if context.get("lgbm_median") is None:
        load_models(context)
    
    model = context.get("lgbm_median")
    feature_cols = context.get("feature_columns")

    if master is None or model is None or feature_cols is None or fs_df is None:
        raise HTTPException(status_code=500, detail="Models or data not loaded.")

    # 1. Get recent data for this SKU
    sku_features = fs_df.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id))
    if len(sku_features) == 0:
        raise HTTPException(status_code=404, detail="SKU/Store pair not found in Feature Store.")

    # 2. Extract base features
    X = sku_features.tail(1).select(feature_cols).to_pandas()
    
    if X.empty:
        raise HTTPException(status_code=400, detail="Insufficient history for SHAP analysis.")

    # Cast categorical features for LightGBM / SHAP
    for c in ["item_id", "store_id", "dept_id", "cat_id"]:
        if c in X.columns:
            X[c] = X[c].astype("category")

    # 3. Compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # SHAP returns a list for multi-output or a single array for regression
    # LightGBM regression usually returns a single array
    if isinstance(shap_values, list):
        # Quantile or Multi-output? For median, it's usually the 0th element
        sv = shap_values[0][0]
    else:
        sv = shap_values[0]

    # 4. Map to DriverItem
    drivers = []
    for i, col in enumerate(feature_cols):
        val = float(sv[i])
        if val == 0: continue
        drivers.append(DriverItem(
            feature=col,
            value=val,
            shap_value=val,
            direction="positive" if val > 0 else "negative"
        ))

    # 5. Sort by absolute impact
    drivers = sorted(drivers, key=lambda d: abs(d.shap_value), reverse=True)[:10]

    return DriversResponse(
        item_id=item_id,
        store_id=store_id,
        drivers=drivers
    )


@router.get("/{item_id}", response_model=DriversResponse)
async def drivers_endpoint_default_store(item_id: str, request: Request) -> DriversResponse:
    """Backward-compatible route: defaults to CA_1 store for item-only requests."""
    return _build_drivers_response(item_id=item_id, store_id="CA_1", request=request)


@router.get("/{store_id}/{item_id}", response_model=DriversResponse)
async def drivers_endpoint_store_item(store_id: str, item_id: str, request: Request) -> DriversResponse:
    """Primary route for Driver Explorer: store/item order."""
    return _build_drivers_response(item_id=item_id, store_id=store_id, request=request)
