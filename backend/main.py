"""FastAPI Application entry point with Bulletproof CORS."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, Request, Response

from backend.routers import (
    agent_chat, cold_start, dashboard, drivers, forecast, inventory, whatif
)
from backend.runtime import load_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    context = {
        "data_dir": os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw"),
        "master_df": None,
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

# BULLETPROOF CORS — custom middleware that always adds headers, even on errors
@app.middleware("http")
async def add_cors_headers(request: Request, call_next):
    if request.method == "OPTIONS":
        response = Response(status_code=204)
    else:
        try:
            response = await call_next(request)
        except Exception as e:
            import traceback
            traceback.print_exc()
            response = Response(status_code=500, content="Internal Server Error")
    
    origin = request.headers.get("origin", "*")
    response.headers["Access-Control-Allow-Origin"] = origin
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, Accept"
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
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.post("/admin/retrain")
async def trigger_retrain():
    """Trigger background model retraining (Simulator)."""
    import subprocess
    import os
    try:
        # In a real system, this would be a Celery task or Ray job.
        # Here we trigger the training script in the background.
        script_path = os.path.join(os.getcwd(), "scripts", "train_model.py")
        subprocess.Popen(["python", script_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"status": "retraining_started", "message": "Global model update initiated in background."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
