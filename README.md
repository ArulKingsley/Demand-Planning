# Demand Forecasting System

Production-oriented demand planning platform built on the M5 dataset.

## Stack
- Frontend: React + Vite + TypeScript + Recharts + TailwindCSS
- Backend: FastAPI + Pydantic + Redis-ready patterns
- ML: LightGBM + Prophet + scikit-learn
- Data: Polars + DuckDB + Parquet-ready pipeline
- Tracking: MLflow
- Agents: Groq (default), Gemini, Ollama fallback

## Quick Start
1. Copy `.env.example` to `.env` and fill API keys.
2. Set `CORS_ORIGINS` to match your frontend origin (defaults include Vite on `5173`/`5174`).
3. Optional: set `RETRAIN_SECRET` to enable `POST /admin/retrain` (same value in `X-Admin-Token`).
4. Install Python dependencies with `pip install -r requirements.txt`.
5. From the `demand-forecasting` folder, start backend: `uvicorn backend.main:app --reload --port 8000`.
6. In `frontend/`, install deps with `npm install` then run `npm run dev`.
7. Run API smoke tests (fast): `python -m pytest tests/test_smoke.py -v` from `demand-forecasting`.
   - Full integration tests (loads sample data, slower): set `RUN_API_INTEGRATION=1` then run the same command.
8. Frontend typecheck: `npm run typecheck` (from `frontend/`).

## Data Path
Default `M5_DATA_DIR` points to `../m5-forecasting-accuracy/data/raw`.
