"""Runtime helpers for shared backend state."""

from __future__ import annotations

from pathlib import Path

from fastapi import Request
import polars as pl

from src.data_loader import load_m5


FAST_LONG_FILE: str = "sales_long_tmp.csv"
CALENDAR_FILE: str = "calendar.csv"
PRICES_FILE: str = "sell_prices.csv"
DEFAULT_FAST_ROWS: int = 1_500_000


def _load_fast_master_df(data_dir: str, max_rows: int = DEFAULT_FAST_ROWS):
    """Load a sampled, joined dataset using pre-melted sales_long_tmp.csv."""
    base = Path(data_dir)
    long_path = base / FAST_LONG_FILE
    calendar_path = base / CALENDAR_FILE
    prices_path = base / PRICES_FILE

    if not long_path.exists() or not calendar_path.exists() or not prices_path.exists():
        return None

    sales_lf = pl.scan_csv(long_path).limit(max_rows)
    # Ensure backward compatibility with existing cache files
    cols = pl.scan_csv(long_path).limit(0).collect().columns
    if "sales" in cols and "units_sold" not in cols:
        sales_lf = sales_lf.rename({"sales": "units_sold"})
    
    calendar_lf = pl.scan_csv(calendar_path).with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        pl.col("event_name_1").is_not_null().alias("has_event_1"),
        pl.col("event_name_2").is_not_null().alias("has_event_2"),
    )
    prices_lf = pl.scan_csv(prices_path)

    return (
        sales_lf.join(calendar_lf, on="d", how="left")
        .join(prices_lf, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .with_columns(
            pl.when(pl.col("state_id") == "CA")
            .then(pl.col("snap_CA"))
            .when(pl.col("state_id") == "TX")
            .then(pl.col("snap_TX"))
            .when(pl.col("state_id") == "WI")
            .then(pl.col("snap_WI"))
            .otherwise(0)
            .cast(pl.Int8)
            .alias("snap_flag"),
            (pl.col("has_event_1") | pl.col("has_event_2"))
            .cast(pl.Int8)
            .alias("is_holiday_or_event"),
        )
        .collect(streaming=True)
    )


def ensure_master_df(request: Request):
    """Load and cache master dataset on first request.

    Returns:
        Polars DataFrame when available, otherwise None.
    """
    context = request.app.state.context
    master_df = context.get("master_df")
    if master_df is not None:
        return master_df

    data_dir = context.get("data_dir")
    try:
        master_df = _load_fast_master_df(data_dir)
        if master_df is None:
            master_df = load_m5(data_dir)
        context["master_df"] = master_df
        context["startup_error"] = None
        return master_df
    except Exception as exc:
        context["startup_error"] = str(exc)
        return None

def load_models(context: dict):
    """Load persistent ML models and feature definitions into the global context."""
    import joblib
    import json
    
    models_dir = Path("models")
    if not models_dir.exists():
        print("WARNING: 'models/' directory not found. Prediction will fallback to mock data.")
        return

    try:
        # Load LightGBM quantiles
        context["lgbm_median"] = joblib.load(models_dir / "lgbm_model.joblib")
        context["lgbm_low"] = joblib.load(models_dir / "lgbm_quantile_low.joblib")
        context["lgbm_high"] = joblib.load(models_dir / "lgbm_quantile_high.joblib")
        
        # Load feature columns
        with open(models_dir / "feature_columns.json", "r") as f:
            context["feature_columns"] = json.load(f)
            
        # Load training metadata (WRMSSE)
        try:
            with open(models_dir / "training_metadata.json", "r") as f:
                context["training_metadata"] = json.load(f)
        except:
            context["training_metadata"] = {"wrmsse_score": 0.0}
            
        print(f"SUCCESS: Loaded 3 LightGBM models and metadata into memory.")
    except Exception as e:
        print(f"ERROR: Failed to load models: {e}")


def calculate_drift(recent_sales: list[float], historical_sales: list[float], threshold: float = 2.0) -> float:
    """Calculate Z-score drift between recent (last 7d) and historical (last 28d) sales.
    
    Returns:
        z_score (float): The calculated drift score.
    """
    import numpy as np
    if len(recent_sales) < 7 or len(historical_sales) < 28:
        return 0.0
        
    recent_mu = np.mean(recent_sales[-7:])
    hist_mu = np.mean(historical_sales)
    hist_std = np.std(historical_sales) + 1e-6
    
    return float(abs(recent_mu - hist_mu) / hist_std)


def estimate_elasticity(prices: list[float], sales: list[float]) -> float:
    """Estimate price elasticity using simple linear regression on log-log data.
    
    Formula: ln(Demand) = alpha + beta * ln(Price)
    Returns: beta (float) - The elasticity coefficient (Expected to be negative).
    """
    import numpy as np
    from sklearn.linear_model import LinearRegression
    if len(prices) < 5 or len(sales) < 5:
        return -2.0 # Default conservative elasticity
        
    prices_np = np.array(prices)
    sales_np = np.array(sales)
    
    log_p = np.log(np.maximum(prices_np, 1e-6)).reshape(-1, 1)
    log_s = np.log(np.maximum(sales_np, 1e-6))
    
    # Simple linear fit
    try:
        model = LinearRegression().fit(log_p, log_s)
        return float(model.coef_[0])
    except:
        return -2.0

def find_optimal_price(base_price: float, base_demand: float, elasticity: float) -> float:
    """Find price that maximizes revenue for a given elasticity.
    
    Uses a simple power-law model: D = D_base * (P / P_base)^elasticity
    Revenue = P * D
    """
    if elasticity >= -1.0:
        # For inelastic demand, revenue increases with price. Cap surge at +30%.
        return base_price * 1.3
    
    # For elastic demand, revenue is maximized at a specific point
    # but in our power law model without cost, it just decays.
    # We suggest a price drop if demand is very elastic to maximize volume.
    if elasticity < -2.5:
        return base_price * 0.85
    return base_price * 0.95

