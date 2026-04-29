# Demand Planning Dashboard

Full-stack demand forecasting and planning workspace built around the M5 dataset. The project combines a FastAPI backend, a Vite React frontend, and forecasting/decision-support endpoints for inventory, cold start, driver analysis, what-if scenarios, and an AI chat assistant.

## What’s Included
- Forecast generation with prediction bands and feature importance output.
- Inventory alerting for stockout and overstock risk.
- Executive summary dashboard for SKU/category performance.
- Driver analysis for category-level explainability.
- Cold-start estimation for new products.
- What-if scenario simulation for pricing and demand changes.
- AI chat support backed by the configured LLM provider.

## Tech Stack
- Frontend: React, Vite, TypeScript, Recharts, TailwindCSS.
- Backend: FastAPI, Pydantic, custom CORS middleware.
- ML: LightGBM, Prophet, scikit-learn.
- Data: Polars, DuckDB, Parquet-ready processing.
- Tracking and runtime support: MLflow, Redis-ready patterns.
- LLM providers: OpenAI, Anthropic, Groq, and optional Ollama fallback.

## Project Structure
- `backend/` - FastAPI application, routers, runtime, and schemas.
- `frontend/` - React UI and API client.
- `src/` - feature engineering and model utilities.
- `scripts/` - training and maintenance helpers.
- `tests/` - smoke and integration checks.
- `models/` - trained model artifacts and metadata.

## Prerequisites
- Python 3.10+.
- Node.js 18+.
- Access to the M5 data directory referenced by `M5_DATA_DIR`.

## Environment Setup
1. Copy `.env.example` to `.env`.
2. Fill in the keys you plan to use: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, and `FRED_API_KEY`.
3. Set `LLM_PROVIDER` to `openai`, `anthropic`, `groq`, or `auto`.
4. Confirm `M5_DATA_DIR` points at your local M5 raw data folder.
5. Set `CORS_ORIGINS` to include your frontend origin if you are not using the defaults.
6. Optional: set `RETRAIN_SECRET` if you want to enable `POST /admin/retrain`.

## Run Locally
Backend:
```powershell
cd demand-forecasting
python -m uvicorn backend.main:app --reload --port 8000
```

Frontend:
```powershell
cd demand-forecasting/frontend
npm install
npm run dev
```

Open the frontend at `http://localhost:5173/` and the backend at `http://127.0.0.1:8000/health`.

## API Endpoints
- `GET /health` - service health check.
- `POST /forecast` - forecast generation.
- `GET /forecast/options` - available item/store combinations.
- `POST /what-if` - scenario simulation.
- `GET /inventory/alerts` - inventory risk summary.
- `POST /cold-start` - cold-start demand estimate.
- `GET /drivers/category/{cat_id}` - category driver analysis.
- `POST /agent-chat` - AI assistant endpoint.
- `GET /dashboard/summary` - executive summary metrics.
- `POST /admin/retrain` - guarded retraining trigger.

## Validation
Backend smoke tests:
```powershell
cd demand-forecasting
python -m pytest tests/test_smoke.py -v
```

Frontend type check and build:
```powershell
cd demand-forecasting/frontend
npm run build
```

## Notes
- The backend defaults to `M5_DATA_DIR=../m5-forecasting-accuracy/data/raw`.
- Frontend API calls are configured for `http://127.0.0.1:8000`.
- If you enable retraining, the backend expects the `X-Admin-Token` header to match `RETRAIN_SECRET`.
