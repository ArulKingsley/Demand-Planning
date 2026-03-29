"""FastAPI Application entry point with CORS and guarded admin routes."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, HTTPException, Request, Response

from backend.routers import (
    agent_chat, cold_start, dashboard, drivers, forecast, inventory, whatif
)
from backend.runtime import load_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    context = {
        "data_dir": os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw"),
        "master_df": None,
        "feature_store_df": None,
        "startup_error": None,
        "lgbm_median": None,
        "lgbm_low": None,
        "lgbm_high": None,
        "feature_columns": None,
        "training_metadata": None,
    }
    app.state.context = context
    # Load ML models at startup
    load_models(context)
    yield
    context["master_df"] = None


app = FastAPI(
    title="Demand Forecasting Command Center", 
    version="0.1.0", 
    lifespan=lifespan,
    redirect_slashes=False
)


def _allowed_cors_origins() -> set[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174",
    )
    return {o.strip() for o in raw.split(",") if o.strip()}


def _cors_allow_origin(request: Request) -> str | None:
    origin = request.headers.get("origin")
    allowed = _allowed_cors_origins()
    if not origin:
        return next(iter(sorted(allowed))) if allowed else None
    if origin in allowed:
        return origin
    return None


# CORS — allowlist only; always add headers on success and error paths
@app.middleware("http")
async def add_cors_headers(request: Request, call_next):
    if request.method == "OPTIONS":
        response = Response(status_code=204)
    else:
        try:
            response = await call_next(request)
        except Exception:
            import traceback
            traceback.print_exc()
            response = Response(status_code=500, content="Internal Server Error")

    allow = _cors_allow_origin(request)
    if allow is not None:
        response.headers["Access-Control-Allow-Origin"] = allow
        response.headers["Access-Control-Allow-Credentials"] = "true"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, Accept, X-Admin-Token"
    response.headers["Access-Control-Max-Age"] = "3600"

    return response

# Routes
app.include_router(forecast.router)
app.include_router(inventory.router)
app.include_router(cold_start.router)
app.include_router(drivers.router)
app.include_router(agent_chat.router)
app.include_router(dashboard.router)
app.include_router(whatif.router)


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/admin/retrain")
async def trigger_retrain(request: Request):
    """Trigger background model retraining. Requires RETRAIN_SECRET and matching X-Admin-Token header."""
    import subprocess

    secret = os.getenv("RETRAIN_SECRET", "").strip()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="Retraining is disabled (set RETRAIN_SECRET in the server environment).",
        )
    token = request.headers.get("x-admin-token", "").strip()
    if token != secret:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token.")

    try:
        script_path = os.path.join(os.getcwd(), "scripts", "train_model.py")
        subprocess.Popen(
            ["python", script_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {
            "status": "retraining_started",
            "message": "Global model update initiated in background.",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
