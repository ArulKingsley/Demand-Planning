"""Demand driver endpoint router using SHAP values."""

from __future__ import annotations

import numpy as np
import polars as pl
import shap
from fastapi import APIRouter, Request, HTTPException, Query

from backend.runtime import ensure_master_df, ensure_feature_store, load_models
from backend.schemas import DriverItem, DriversResponse


router = APIRouter(prefix="/drivers", tags=["drivers"])


def _cast_categoricals(frame, columns: list[str]) -> None:
    for col in ["item_id", "store_id", "dept_id", "cat_id"]:
        if col in columns:
            frame[col] = frame[col].astype("category")


def _extract_shap_matrix(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        matrix = np.asarray(shap_values[0])
    else:
        matrix = np.asarray(shap_values)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix


def _build_item_drivers_response(item_id: str, store_id: str, request: Request) -> DriversResponse:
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
    available_cols = [col for col in feature_cols if col in sku_features.columns]
    if not available_cols:
        raise HTTPException(status_code=500, detail="No overlap between model features and feature store columns.")

    X = sku_features.tail(1).select(available_cols).to_pandas()
    
    if X.empty:
        raise HTTPException(status_code=400, detail="Insufficient history for SHAP analysis.")

    # Cast categorical features for LightGBM / SHAP
    _cast_categoricals(X, available_cols)

    # 3. Compute SHAP values
    explainer = shap.TreeExplainer(model)
    sv = _extract_shap_matrix(explainer.shap_values(X))[0]

    # 4. Map to DriverItem
    drivers = []
    for i, col in enumerate(available_cols):
        val = float(sv[i])
        if val == 0:
            continue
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


def _build_category_drivers_response(cat_id: str, request: Request, store_id: str | None) -> DriversResponse:
    """Return category-level (cat_id) drivers by aggregating SHAP values."""
    fs_df = ensure_feature_store(request)
    context = request.app.state.context

    if context.get("lgbm_median") is None:
        load_models(context)

    model = context.get("lgbm_median")
    feature_cols = context.get("feature_columns")

    if fs_df is None or model is None or feature_cols is None:
        raise HTTPException(status_code=500, detail="Models or feature store not loaded.")

    category_rows = fs_df.filter(pl.col("cat_id") == cat_id)
    if store_id:
        category_rows = category_rows.filter(pl.col("store_id") == store_id)

    if len(category_rows) == 0:
        scope = f"cat_id={cat_id}, store_id={store_id}" if store_id else f"cat_id={cat_id}"
        raise HTTPException(status_code=404, detail=f"No feature rows found for {scope}.")

    # Keep the latest feature row per item/store to represent current category behavior.
    if "date" in category_rows.columns:
        category_rows = category_rows.sort("date")
    latest_rows = category_rows.group_by(["item_id", "store_id"], maintain_order=True).tail(1)

    # Bound SHAP runtime on very large categories.
    if len(latest_rows) > 200:
        latest_rows = latest_rows.sample(n=200, seed=42)

    available_cols = [col for col in feature_cols if col in latest_rows.columns]
    if not available_cols:
        raise HTTPException(status_code=500, detail="No overlap between model features and category feature rows.")

    X = latest_rows.select(available_cols).to_pandas()
    if X.empty:
        raise HTTPException(status_code=400, detail="Insufficient category history for SHAP analysis.")

    _cast_categoricals(X, available_cols)

    explainer = shap.TreeExplainer(model)
    sv_matrix = _extract_shap_matrix(explainer.shap_values(X))

    mean_signed = sv_matrix.mean(axis=0)
    mean_abs = np.abs(sv_matrix).mean(axis=0)

    drivers: list[DriverItem] = []
    for i, col in enumerate(available_cols):
        impact = float(mean_abs[i])
        signed = float(mean_signed[i])
        if impact == 0:
            continue
        drivers.append(
            DriverItem(
                feature=col,
                value=signed,
                shap_value=signed,
                direction="positive" if signed >= 0 else "negative",
            )
        )

    drivers = sorted(drivers, key=lambda d: abs(d.shap_value), reverse=True)[:10]

    return DriversResponse(
        item_id=cat_id,
        store_id=store_id or "ALL",
        drivers=drivers,
    )


@router.get("/category/{cat_id}", response_model=DriversResponse)
async def drivers_endpoint_category(
    cat_id: str,
    request: Request,
    store_id: str | None = Query(default=None),
) -> DriversResponse:
    """Category-level Driver Explorer route (aggregated by cat_id)."""
    return _build_category_drivers_response(cat_id=cat_id, request=request, store_id=store_id)


@router.get("/{item_id}", response_model=DriversResponse)
async def drivers_endpoint_default_store(
    item_id: str,
    request: Request,
    store_id: str = Query(default="CA_1"),
) -> DriversResponse:
    """Backward-compatible route: supports optional ?store_id=... query and defaults to CA_1."""
    return _build_item_drivers_response(item_id=item_id, store_id=store_id, request=request)


@router.get("/{store_id}/{item_id}", response_model=DriversResponse)
async def drivers_endpoint_store_item(store_id: str, item_id: str, request: Request) -> DriversResponse:
    """Primary route for Driver Explorer: store/item order."""
    return _build_item_drivers_response(item_id=item_id, store_id=store_id, request=request)
