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
2. Install Python dependencies with `pip install -r requirements.txt`.
3. Start backend with `uvicorn backend.main:app --reload`.
4. In `frontend/`, install deps with `npm install` then run `npm run dev`.

## Data Path
Default `M5_DATA_DIR` points to `../m5-forecasting-accuracy/data/raw`.
